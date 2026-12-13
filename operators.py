"""PPT attention operators on common preprojected Q/K/V tensors.

All functions below implement one layer on a single synthetic sample.
The attention kernels use PyTorch, with compact KV gathers for sparse branches.
"""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass
class Branch:
    indices: torch.Tensor              # [T_query, G or 1, selected slots]
    visible: torch.Tensor              # same shape, False for padded/future slots
    rows: torch.Tensor | None = None   # subset of the original query rows
    bias: torch.Tensor | None = None   # optional [T_query, H, selected slots]


def grouped(q, k, v, mask, bias=None, precise=False):
    """Grouped attention for K/V already gathered as [T, G, S, D].

    返回 (输出, fp32 注意力概率)。precise=True 时 QK^T 用 fp32 累加，与融合 kernel
    （bf16 输入、fp32 累加器）的数值一致，用于需要按分数排序选块的分支。
    """
    num_groups = k.shape[1]
    q = q.reshape(len(q), num_groups, -1, q.shape[-1])
    if precise:
        scores = torch.einsum("tghd,tgsd->tghs", q.float(), k.float()) * q.shape[-1] ** -0.5
    else:
        scores = (torch.einsum("tghd,tgsd->tghs", q, k) * q.shape[-1] ** -0.5).float()
    if bias is not None:
        scores = scores + bias.reshape_as(scores)
    scores = scores.masked_fill(~mask[:, :, None], -torch.inf)
    probs = torch.softmax(scores, dim=-1).nan_to_num()
    output = torch.einsum("tghs,tgsd->tghd", probs.to(v.dtype), v).reshape_as(q.flatten(1, 2))
    return output, probs


def attend(q, k, v, branch, chunk):
    """Gather only indexed KV slots in bounded query batches."""
    queries = q if branch.rows is None else q[branch.rows]
    groups = torch.arange(k.shape[1], device=k.device)[None, :, None]
    result = torch.empty_like(queries)
    for start in range(0, len(queries), chunk):
        end = start + chunk
        ix = branch.indices[start:end].clamp(0, len(k) - 1)
        bias = None if branch.bias is None else branch.bias[start:end]
        values, _ = grouped(queries[start:end], k[ix, groups], v[ix, groups], branch.visible[start:end], bias)
        result[start:end] = values
    return result


def causal_plan(indices, query_positions, length):
    if indices.ndim == 2:
        indices = indices[:, None]
    valid = (indices >= 0) & (indices < length) & (indices <= query_positions[:, None, None])
    return Branch(indices, valid)


def sparse_transformer_plan(length, device, span, tail, mode):
    pos = torch.arange(length, device=device)
    if mode == "strided":
        local = pos[:, None] - torch.arange(span, device=device)
        # These offsets are outside the local window, avoiding duplicate keys.
        distant = pos[:, None] - span * torch.arange(1, (length - 1) // span + 1, device=device)
        return causal_plan(torch.cat((local, distant), dim=1), pos, length)
    segment = pos // span
    local = segment[:, None] * span + torch.arange(span, device=device)
    ends = (torch.arange(math.ceil(length / span), device=device) + 1) * span
    distant = (ends[:, None] - torch.arange(tail, 0, -1, device=device)).flatten()
    distant = distant.expand(length, -1).masked_fill(distant // span >= segment[:, None], -1)
    return causal_plan(torch.cat((local, distant), dim=1), pos, length)


def bigbird_plan(length, groups, device, block, random_blocks, causal, seed):
    """Block topology from BigBird. Random links are fixed per KV group in this adapter."""
    rng = torch.Generator().manual_seed(seed)
    blocks = math.ceil(length / block)
    global_blocks = {0, blocks - 1}
    # Dense global-query blocks are evaluated separately, keeping other rows compact.
    global_rows = torch.cat([torch.arange(b * block, min(length, (b + 1) * block), device=device)
                             for b in sorted(global_blocks)])
    global_index = torch.arange(length, device=device).expand(len(global_rows), 1, -1)
    global_valid = global_index <= global_rows[:, None, None] if causal else torch.ones_like(global_index, dtype=torch.bool)
    result = [Branch(global_index, global_valid, global_rows)]
    if blocks <= 2:
        return result

    layout = []
    width = 0
    for b in range(1, blocks - 1):
        local = global_blocks | {b - 1, b, b + 1}
        if b == 1:
            forbidden = {blocks - 2}
        elif b == blocks - 2:
            forbidden = {1}
        else:
            forbidden = set()
        options = [i for i in range(blocks) if i not in local | forbidden and (not causal or i <= b)]
        connections = []
        for _ in range(groups):
            sampled = torch.randperm(len(options), generator=rng)[:random_blocks].tolist()
            keys = sorted(local | {options[i] for i in sampled})
            connections.append(keys)
            width = max(width, len(keys))
        layout.append(connections)

    padded = [[row + [-1] * (width - len(row)) for row in group_rows] for group_rows in layout]
    block_ids = torch.tensor(padded, device=device)
    idx = (block_ids[..., None] * block + torch.arange(block, device=device)).flatten(2)
    idx = idx.repeat_interleave(block, dim=0)
    rows = torch.arange(block, (blocks - 1) * block, device=device)
    valid = (idx >= 0) & (idx < length)
    if causal:
        valid &= idx <= rows[:, None, None]
    result.append(Branch(idx, valid, rows))
    return result


def partition_windows(side, window, dilation, device):
    """Phase-offset dilated 2D windows. Each position is covered once per dilation."""
    step = window * dilation
    if side % step:
        raise ValueError(f"image side {side} must be divisible by window*dilation={step}")
    return (torch.arange(side * side, device=device)
            .reshape(side // step, window, dilation, side // step, window, dilation)
            .permute(0, 3, 2, 5, 1, 4).reshape(-1, window * window))


def acc_vit_plan(side, window, dilations, device, causal, relative_bias=None):
    length = side * side
    positions = torch.arange(length, device=device)
    plans = []
    for branch_index, dilation in enumerate(dilations):
        windows = partition_windows(side, window, dilation, device)
        # Map every query token back to the window it belongs to.
        idx = windows.repeat_interleave(window * window, dim=0)[windows.flatten().argsort()]
        plan = (causal_plan(idx, positions, length) if causal else
                Branch(idx[:, None], torch.ones_like(idx[:, None], dtype=torch.bool)))
        if relative_bias is not None:
            # 相对位移以各分支的 dilation 为单位。表格按 [H, Δrow, Δcol] 查询。
            row = (idx // side - positions[:, None] // side) // dilation + window - 1
            col = (idx % side - positions[:, None] % side) // dilation + window - 1
            plan.bias = relative_bias[branch_index][:, row, col].transpose(0, 1)
        plans.append(plan)
    return plans


def run_fixed(q, k, v, plans, chunk, output_mode, gates=None):
    if output_mode == "disjoint_rows":
        result = torch.empty_like(q)
        for plan in plans:
            result[plan.rows] = attend(q, k, v, plan, chunk)
        return result
    if gates is None:
        return attend(q, k, v, plans[0], chunk)
    result = torch.zeros_like(q)
    for branch, gate in zip(plans, gates):
        result += attend(q, k, v, branch, chunk) * gate
    return result


def acc_vit_gates(features, gate_weight, gate_bias, branches):
    """Map each token/head to per-channel branch weights through a shared projection."""
    logits = F.gelu(F.linear(features, gate_weight, gate_bias))
    # [T, H, B * D] → [T, H, B, D]。只在 B（分支）维归一化。
    return (logits.unflatten(-1, (branches, features.shape[-1])).float()
            .softmax(dim=-2).permute(2, 0, 1, 3).to(features.dtype))


def acc_vit(q, k, v, plans, chunk, gate_weight, gate_bias):
    # 算子实验使用同一份预投影 Q 作为门控输入，每个位置仅使用自己的特征。
    gates = acc_vit_gates(q, gate_weight, gate_bias, len(plans))
    return run_fixed(q, k, v, plans, chunk, "fused", gates)


def canonical_blocks(picks, current, block_count, top_blocks):
    """把 [T, G, K'] 的 top-k 块号整理成原生 kernel 的 ABI：未来块置 -1，升序，-1 放末尾，补齐到 K。"""
    invalid = (picks > current) | (picks < 0)
    picks = picks.masked_fill(invalid, block_count).sort(dim=-1).values
    picks = picks.masked_fill(picks == block_count, -1)
    return F.pad(picks, (0, max(0, top_blocks - picks.shape[-1])), value=-1)


def nsa(q, k, v, window_plan, gates, weight_k, weight_v, chunk,
        compress_size=32, stride=16, select_size=64, top_blocks=16, picks=None, return_picks=False):
    """NSA core: learned window compression, GQA-shared selection and local branch.

    picks：外部给定的块表 [G, T, K]（升序、-1 填充，即上游 topk_idx 的格式）。给定时跳过自己的选块，
    用于和硬件 kernel 做同索引对照。return_picks=True 时额外返回本实现用的块表（同一格式，int32）。
    """
    length, groups, _ = k.shape
    local = attend(q, k, v, window_plan, chunk) * gates[..., 2, None]
    ck, cv = k[:0], v[:0]
    if length >= compress_size:
        # 对每个完整压缩窗口应用位置相关的投影。
        windows_k = k.unfold(0, compress_size, stride).movedim(-1, 2)
        windows_v = v.unfold(0, compress_size, stride).movedim(-1, 2)
        ck = F.gelu(torch.einsum("sgld,ldf->sgf", windows_k, weight_k))
        cv = F.gelu(torch.einsum("sgld,ldf->sgf", windows_v, weight_v))
    ends = torch.arange(len(ck), device=k.device) * stride + compress_size - 1
    blocks = torch.arange(math.ceil(length / select_size), device=k.device)
    # Count stride-sized overlapping segments, as in the upstream transform_score.
    # A window can contribute to two adjacent blocks with different weights.
    intersection_start = torch.maximum(ends[None] - compress_size + 1, blocks[:, None] * select_size)
    intersection_stop = torch.minimum(ends[None] + 1, (blocks[:, None] + 1) * select_size)
    overlap = ((intersection_stop - intersection_start).clamp_min(0) // stride).float()
    result = torch.empty_like(q)
    group_ids = torch.arange(groups, device=k.device)[None, :, None]
    block_offsets = torch.arange(select_size, device=k.device)
    used = []
    for start in range(0, length, chunk):
        stop = min(start + chunk, length)
        pos = torch.arange(start, stop, device=k.device)
        current = pos[:, None] // select_size
        probs = None
        if len(ck):
            cmp_visible = ends <= pos[:, None]
            cmp_k = ck.transpose(0, 1).expand(len(pos), -1, -1, -1)
            cmp_v = cv.transpose(0, 1).expand_as(cmp_k)
            # 概率要用来排序选块，分数按 fp32 累加，和上游 kernel 的精度一致。
            cmp_out, probs = grouped(q[start:stop], cmp_k, cmp_v, cmp_visible[:, None], precise=True)
        else:
            # 短于压缩窗时，只把压缩贡献置零。下方仍执行原始 KV 选块。
            cmp_out = torch.zeros_like(q[start:stop])
        if picks is None:
            if probs is None:
                scores = torch.zeros((len(pos), groups, len(blocks)), dtype=torch.float32, device=k.device)
            else:
                scores = probs.sum(dim=2) @ overlap.T
            visible_blocks = blocks <= current
            # Reserve unique first/previous/current blocks inside the total budget.
            scores = scores.masked_fill(~visible_blocks[:, None], -torch.inf)
            scores = scores.masked_fill(blocks == 0, torch.inf)
            scores = scores.masked_fill(((blocks == current) | (blocks == current - 1))[:, None], torch.inf)
            chosen = scores.topk(min(top_blocks, len(blocks)), dim=-1).indices
        else:
            chosen = picks[:, start:stop].transpose(0, 1).to(torch.long)
        if return_picks:
            used.append(canonical_blocks(chosen, current[:, :, None], len(blocks), top_blocks))
        idx = (chosen[..., None] * select_size + block_offsets).flatten(2)
        visible = (idx >= 0) & (idx < length) & (idx <= pos[:, None, None])
        idx = idx.clamp(0, length - 1)
        selected, _ = grouped(q[start:stop], k[idx, group_ids], v[idx, group_ids], visible)
        result[start:stop] = (cmp_out * gates[start:stop, :, 0, None] +
                              selected * gates[start:stop, :, 1, None] + local[start:stop])
    if return_picks:
        return result, torch.cat(used).permute(1, 0, 2).to(torch.int32).contiguous()
    return result


def msa_block_ids(index_q, index_k, positions, block_size, top_blocks):
    """MSA v1: each GQA group ranks blocks by max causal index-query/key logit."""
    # 打分只用来排序。原生 kernel 对 bf16 输入做 fp32 累加，这里保持同样的精度，
    # 否则 bf16 的舍入会把相邻分数的块排反，selection_agreement 失去参考意义。
    scores = torch.einsum("tgi,si->tgs", index_q.float(), index_k.float())
    keys = torch.arange(len(index_k), device=index_k.device)
    scores = scores.masked_fill(keys > positions[:, None, None], -torch.inf)
    scores = F.pad(scores, (0, (-len(index_k)) % block_size), value=-torch.inf)
    block_scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    # Reserve the current block inside the total budget, as in the v1 causal main branch.
    current = positions[:, None, None].expand(-1, index_q.shape[1], 1) // block_size
    block_scores.scatter_(-1, current, torch.inf)
    return block_scores.topk(min(top_blocks, block_scores.shape[-1]), dim=-1).indices


def msa_selected_blocks(index_q, index_k, chunk, block_size=128, top_blocks=16):
    """Return sorted [KV groups, query tokens, top-k] indices with -1 padding."""
    rows = []
    block_count = math.ceil(len(index_k) / block_size)
    index_k = index_k.float()
    for start in range(0, len(index_q), chunk):
        stop = min(start + chunk, len(index_q))
        pos = torch.arange(start, stop, device=index_q.device)
        picks = msa_block_ids(index_q[start:stop], index_k, pos, block_size, top_blocks)
        # 早期 query 的合法块可能不足 Top-K。排序后把无效块放在末尾。
        rows.append(canonical_blocks(picks, pos[:, None, None] // block_size, block_count, top_blocks))
    return torch.cat(rows).permute(1, 0, 2).to(torch.int32).contiguous()


def msa_attention_from_blocks(q, k, v, blocks, chunk, block_size=128):
    """The reference attention accepts exactly the same block IDs as the GPU kernel."""
    output = torch.empty_like(q)
    offsets = torch.arange(block_size, device=q.device)
    groups = torch.arange(k.shape[1], device=q.device)[None, :, None]
    for start in range(0, len(q), chunk):
        end = min(start + chunk, len(q))
        pos = torch.arange(start, end, device=q.device)
        picks = blocks[:, start:end].transpose(0, 1).to(torch.long)
        branch = causal_plan((picks[..., None] * block_size + offsets).flatten(2), pos, len(k))
        ix = branch.indices.clamp(0, len(k) - 1)
        output[start:end], _ = grouped(q[start:end], k[ix, groups], v[ix, groups], branch.visible)
    return output


def msa(q, k, v, index_q, index_k, chunk, block_size=128, top_blocks=16):
    blocks = msa_selected_blocks(index_q, index_k, chunk, block_size, top_blocks)
    return msa_attention_from_blocks(q, k, v, blocks, chunk, block_size)
