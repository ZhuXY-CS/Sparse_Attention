"""FlexAttention 融合 kernel 后端：Dense、Sparse Transformer、BigBird、ACC-ViT。

FlexAttention（PyTorch >= 2.5）把 mask_mod / score_mod 编译进一个 Triton
FlashAttention kernel。create_block_mask 先按 BLOCK_SIZE×BLOCK_SIZE 的块
求出哪些 tile 全空、哪些全满、哪些部分可见。kernel 只遍历非空 tile，
满块跳过 mask_mod，部分块逐元素调用 mask_mod。三种固定图样因此真正
按块跳过计算，且不需要像 PyTorch gather 路径那样复制 KV。

语义与 operators.py 的参考实现逐元素一致，benchmark 在计时外做数值对照。
输入布局沿用 benchmark：q [T, H, D]，k/v [T, G, D]，GQA 由 enable_gqa 处理。
"""
import math

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from operators import acc_vit_gates

try:  # 多种长度×方法会触发多次编译，默认上限 8 会退回很慢的 eager 实现。
    import torch._dynamo.config as _dynamo_config
    for _name in ("recompile_limit", "cache_size_limit"):
        if hasattr(_dynamo_config, _name):
            setattr(_dynamo_config, _name, 256)
    for _name in ("accumulated_recompile_limit", "accumulated_cache_size_limit"):
        if hasattr(_dynamo_config, _name):
            setattr(_dynamo_config, _name, 4096)
except Exception:  # pragma: no cover
    pass

_compiled = None


def compiled_flex():
    global _compiled
    if _compiled is None:
        _compiled = torch.compile(flex_attention, dynamic=False)
    return _compiled


def to_bhld(x):
    return x.transpose(0, 1).unsqueeze(0).contiguous()


_compiled_mask = None


def block_mask(mask_mod, length, heads, device, block_size, kv_length=None):
    # H=None 表示所有头共用一张块表。BigBird 的随机块依赖 KV 组，需要传入 H。
    # 编译后按 tile 求值，避免 32K 长度时物化 L×L 的布尔矩阵。
    global _compiled_mask
    if _compiled_mask is None:
        _compiled_mask = torch.compile(create_block_mask)
    return _compiled_mask(mask_mod, 1, heads, length, length if kv_length is None else kv_length,
                          device=device, BLOCK_SIZE=block_size)


def _listed_area(num, idx, q_len, kv_len, block_q, block_k):
    """一张块表列出的 tile 与序列范围的交集面积，形状 [B, H]。"""
    rows, slots = idx.shape[-2], idx.shape[-1]
    kv_blocks = -(-kv_len // block_k)
    heights = (q_len - torch.arange(rows, device=idx.device) * block_q).clamp(0, block_q)
    widths = (kv_len - torch.arange(kv_blocks, device=idx.device) * block_k).clamp(0, block_k)
    listed = torch.arange(slots, device=idx.device) < num[..., None]
    covered = (widths[idx.long().clamp(0, kv_blocks - 1)] * listed).sum(-1)
    return (covered * heights).sum(-1)


def tile_area(mask, batch=1):
    """一个 head 上 kernel 遍历的 tile 面积（元素数）。

    tile 超出序列末尾的部分不计：序列长度是 BLOCK_SIZE 的整数倍时每个 tile 都按完整 BLOCK_SIZE² 计，
    序列比一个 tile 还短时（例如 factorized 的跨步分支在 4K 下只有 32 个 token）只计实际的 Lq×Lk。
    BlockMask 带 head 维时（BigBird）取各 head 的平均。batch 用于同一张 mask 被批量复用的情形。
    """
    q_len, kv_len = mask.seq_lengths
    block_q, block_k = mask.BLOCK_SIZE
    area = _listed_area(mask.kv_num_blocks, mask.kv_indices, q_len, kv_len, block_q, block_k)
    if mask.full_kv_num_blocks is not None:
        area = area + _listed_area(mask.full_kv_num_blocks, mask.full_kv_indices, q_len, kv_len, block_q, block_k)
    return batch * area.double().mean().item()


def density(mask, length=None):
    """block_density 的统一口径：所有 attention 调用遍历的 tile 面积之和 / L²。

    单次调用时就是非空 tile 的比例，稠密因果约为 0.5。多分支方法把各分支相加，可能超过 1。
    """
    length = mask.seq_lengths[0] if length is None else length
    return tile_area(mask) / length**2


class FlexCase:
    """准备好的 Flex 调用。block mask 和输入布局都在计时外构造。"""

    def __init__(self, q, k, v, mask, score_mod=None):
        self.q, self.k, self.v = to_bhld(q), to_bhld(k), to_bhld(v)
        self.mask, self.score_mod = mask, score_mod
        self.flex = compiled_flex()

    def __call__(self):
        out = self.flex(self.q, self.k, self.v, score_mod=self.score_mod,
                        block_mask=self.mask, enable_gqa=True)
        return out[0].transpose(0, 1)


def dense_flex(q, k, v, causal, block_size=128):
    length = len(q)
    mask = None
    if causal:
        mask = block_mask(lambda b, h, qi, ki: ki <= qi, length, None, q.device, block_size)
    return FlexCase(q, k, v, mask), (1.0 if mask is None else density(mask))


def sparse_transformer_flex(q, k, v, span, tail, mode, block_size=128):
    """与 sparse_transformer_plan 相同的连接：strided 取局部窗与跨步列的并集，fixed 取同段与历史段尾。"""
    if mode == "strided":
        def mask_mod(b, h, qi, ki):
            d = qi - ki
            return (d >= 0) & ((d < span) | (d % span == 0))
    else:
        def mask_mod(b, h, qi, ki):
            same = (ki // span == qi // span) & (ki <= qi)
            summary = (ki // span < qi // span) & (ki % span >= span - tail)
            return same | summary
    mask = block_mask(mask_mod, len(q), None, q.device, block_size)
    return FlexCase(q, k, v, mask), density(mask)


def merge_lse(parts):
    """按 log-sum-exp 合并若干个不相交 KV 子集上的 attention，结果等于在并集上做一次 softmax。"""
    lses = torch.stack([lse for _, lse in parts]).float()        # [P, H, T]
    total = torch.logsumexp(lses, dim=0)
    weights = torch.exp(lses - total).nan_to_num()               # 全空分支的权重为 0
    out = sum(o.float() * w.transpose(0, 1)[..., None] for (o, _), w in zip(parts, weights))
    return out.to(parts[0][0].dtype)


class SparseTransformerFactorized:
    """Sparse Transformer 的 factorized 思路（OpenAI attention.py 的 strided_transpose）：把并集拆成两个 KV 互不相交的分支，各自稠密，再用 LSE 合并。

    逐 token 的跨步列（以及 fixed 的段尾）在每个 128×128 tile 里都有一个可见元素，
    Flex 直接按掩码执行时几乎无法跳过 tile。拆分后：
      strided：局部窗 0<=q-k<span 是带状 → 只有对角附近的 tile；
               跨步分支把序列看作 [L/span, span] 再转置，同余类 c 的 token 连续排列，
               变成 span 个长度 L/span 的严格因果小 attention（批量执行）。
      fixed：  同段因果是块对角；段尾 token 先紧凑地拼成 (L/span)*tail 个 KV，再按段号做因果。
    两种拆分都没有重复 KV，所以 LSE 合并与参考实现在数学上相同。

    计时口径：block mask 在计时外构造；把 Q/K/V 重排成跨步布局（或抽出段尾 KV）是这一层
    自己的开销，放在 __call__ 里计入延迟，与 AccVitWindowSDPA 的窗口 gather 口径一致。
    """

    def __init__(self, q, k, v, span, tail, mode, block_size=128):
        length = len(q)
        if length % span:
            raise ValueError("factorized Sparse Transformer needs length divisible by local span")
        self.mode, self.span, self.tail, self.flex = mode, span, tail, compiled_flex()
        self.raw_q, self.raw_k, self.raw_v = q, k, v
        self.q, self.k, self.v = to_bhld(q), to_bhld(k), to_bhld(v)
        self.rows = rows = length // span
        if mode == "strided":
            local = block_mask(lambda b, h, qi, ki: (ki <= qi) & (qi - ki < span), length, None, q.device, block_size)
            self.strided_mask = block_mask(lambda b, h, qi, ki: ki < qi, rows, None, q.device, block_size)
            # 跨步分支是 span 个批次共用一张 [rows, rows] 的 mask。
            branch_area = tile_area(self.strided_mask, batch=span)
        else:
            local = block_mask(lambda b, h, qi, ki: (ki <= qi) & (ki // span == qi // span),
                               length, None, q.device, block_size)
            self.summary_mask = block_mask(lambda b, h, qi, ki: ki // tail < qi // span,
                                           length, None, q.device, block_size, rows * tail)
            branch_area = tile_area(self.summary_mask)
        self.local_mask = local
        # 两个分支都计入；只看局部分支的值另存为 local_density。
        self.local_density = density(local, length)
        self.density = (tile_area(local) + branch_area) / length**2

    def _columns(self, x):
        # [L, H, D] → [span, H, L/span, D]：位置 r*span+c 落到批 c 的第 r 个。
        return x.reshape(self.rows, self.span, *x.shape[1:]).permute(1, 2, 0, 3).contiguous()

    def _segment_tails(self, x):
        # 每段最后 tail 个 token 紧凑拼接成 [1, G, (L/span)*tail, D]。
        return to_bhld(x.reshape(self.rows, self.span, *x.shape[1:])[:, self.span - self.tail:].flatten(0, 1))

    def _run(self, q, k, v, mask):
        # CPU 的 Inductor 尚不支持 return_lse，CPU 上只用 eager 版做功能核对。
        flex = flex_attention if q.device.type == "cpu" else self.flex
        out, lse = flex(q, k, v, block_mask=mask, enable_gqa=True, return_lse=True)
        return out, lse

    def __call__(self):
        out, lse = self._run(self.q, self.k, self.v, self.local_mask)
        parts = [(out[0].transpose(0, 1), lse[0])]
        if self.mode == "strided":
            qs, ks, vs = [self._columns(x) for x in (self.raw_q, self.raw_k, self.raw_v)]
            so, sl = self._run(qs, ks, vs, self.strided_mask)                   # [span, H, L/span, *]
            heads, dim = so.shape[1], so.shape[-1]
            so = so.permute(2, 0, 1, 3).reshape(-1, heads, dim)                # 回到 [L, H, D]
            sl = sl.permute(1, 2, 0).reshape(heads, -1)
            parts.append((so, sl))
        else:
            ksum, vsum = self._segment_tails(self.raw_k), self._segment_tails(self.raw_v)
            so, sl = self._run(self.q, ksum, vsum, self.summary_mask)
            parts.append((so[0].transpose(0, 1), sl[0]))
        return merge_lse(parts)


def bigbird_layout(plans, length, groups, block):
    """把 bigbird_plan 的 gather 表还原成 [G, 块行, 块列] 的布尔块表。"""
    blocks = math.ceil(length / block)
    device = plans[0].indices.device
    layout = torch.zeros(groups, blocks, blocks, dtype=torch.bool, device=device)
    global_rows = plans[0].rows
    layout[:, (global_rows // block).unique()] = True
    if len(plans) > 1:
        middle = plans[1]
        # 同一块内所有 query 的 gather 表相同，取每块第一行即可。
        firsts = torch.arange(0, len(middle.rows), block, device=device)
        idx = middle.indices[firsts]                       # [块数, G, S]
        valid = (idx >= 0) & (idx < length)
        row_blocks = (middle.rows[firsts] // block)[:, None, None].expand_as(idx)
        group_ids = torch.arange(groups, device=device)[None, :, None].expand_as(idx)
        key_blocks = idx.clamp(0, length - 1) // block
        layout[group_ids[valid], row_blocks[valid], key_blocks[valid]] = True
    return layout


def bigbird_flex(q, k, v, plans, groups, block, causal, block_size=128):
    heads = q.shape[1]
    rep = heads // groups
    layout = bigbird_layout(plans, len(q), groups, block)

    def mask_mod(b, h, qi, ki):
        allowed = layout[h // rep, qi // block, ki // block]
        return allowed & (ki <= qi) if causal else allowed

    mask = block_mask(mask_mod, len(q), heads, q.device, block_size)
    return FlexCase(q, k, v, mask), density(mask)


class AccVitFlex:
    """每个 dilation 一次 Flex 调用：mask_mod 表达分相窗口，score_mod 加相对位置偏置。

    三个分支的输出再按 acc_vit_gates 的输入依赖门控融合，门控计算在计时内。
    """

    def __init__(self, q, k, v, side, window, dilations, causal, relative_bias,
                 gate_weight, gate_bias, block_size=128):
        self.raw_q, self.gate_weight, self.gate_bias = q, gate_weight, gate_bias
        self.branches = []
        densities = []
        for branch, d in enumerate(dilations):
            step = window * d
            table = relative_bias[branch].contiguous()     # [H, 2w-1, 2w-1]

            def mask_mod(b, h, qi, ki, step=step, d=d):
                qr, qc, kr, kc = qi // side, qi % side, ki // side, ki % side
                same = ((qr // step == kr // step) & (qr % d == kr % d) &
                        (qc // step == kc // step) & (qc % d == kc % d))
                return same & (ki <= qi) if causal else same

            def score_mod(score, b, h, qi, ki, d=d, table=table):
                # 窗口内位移一定是 d 的整数倍。mask 外的位置也会被求值，故先 clamp。
                row = ((ki // side - qi // side) // d + window - 1).clamp(0, 2 * window - 2)
                col = ((ki % side - qi % side) // d + window - 1).clamp(0, 2 * window - 2)
                return score + table[h, row, col]

            mask = block_mask(mask_mod, len(q), None, q.device, block_size)
            densities.append(density(mask))
            self.branches.append(FlexCase(q, k, v, mask, score_mod))
        self.density = sum(densities)  # 三个分支各遍历一遍 tile，面积相加

    def __call__(self):
        gates = acc_vit_gates(self.raw_q, self.gate_weight, self.gate_bias, len(self.branches))
        result = torch.zeros_like(self.raw_q)
        for case, gate in zip(self.branches, gates):
            result += case() * gate
        return result


class AccVitWindowSDPA:
    """Swin / MaxViT 式窗口实现：先把每个 dilation 窗口的 token 重排成连续段，再做批量稠密 SDPA。

    栅格顺序下，一个 4×4 的 dilation 窗口散布在多行，Flex 的 128×128 tile 几乎都只部分可见，
    无法按块跳过。重排后注意力变成块对角，每个窗口是一个 16×16 的小矩阵，
    相对位置偏置（和栅格因果约束）合成一个 [H, 16, 16] 的 attn_mask，所有窗口共用。
    """

    def __init__(self, q, k, v, side, window, dilations, causal, relative_bias, gate_weight, gate_bias):
        from operators import partition_windows
        self.q, self.k, self.v = q, k, v
        self.gate_weight, self.gate_bias = gate_weight, gate_bias
        heads = q.shape[1]
        slots = torch.arange(window * window, device=q.device)
        dr = slots[None, :] // window - slots[:, None] // window + window - 1   # [query slot, key slot]
        dc = slots[None, :] % window - slots[:, None] % window + window - 1
        self.branches = []
        for branch, d in enumerate(dilations):
            windows = partition_windows(side, window, d, q.device)            # [nW, w*w] token id
            bias = relative_bias[branch][:, dr, dc].float()                   # [H, w*w, w*w]
            if causal:
                # 窗口内槽位顺序与栅格顺序一致，因果约束就是槽位下三角。
                bias = bias.masked_fill(slots[None, :] > slots[:, None], -torch.inf)
            self.branches.append((windows, bias.to(q.dtype)[None].expand(len(windows), heads, -1, -1)))
        # 每个分支是 L/w² 个 w²×w² 的稠密小矩阵，面积 L·w²。与 block_density 同一口径。
        self.density = len(dilations) * window * window / len(q)

    def __call__(self):
        gates = acc_vit_gates(self.q, self.gate_weight, self.gate_bias, len(self.branches))
        result = torch.zeros_like(self.q)
        for (windows, bias), gate in zip(self.branches, gates):
            qw = self.q[windows].transpose(1, 2)                              # [nW, H, w*w, D]
            kw, vw = self.k[windows].transpose(1, 2), self.v[windows].transpose(1, 2)
            out = F.scaled_dot_product_attention(qw, kw, vw, attn_mask=bias, enable_gqa=True)
            branch = torch.empty_like(self.q)
            branch[windows.flatten()] = out.transpose(1, 2).flatten(0, 1)
            result += branch * gate
        return result
