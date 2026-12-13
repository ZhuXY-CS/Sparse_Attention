"""按需加载公开 GPU 算子。只有显式选择该后端时才需要第三方扩展。

MSA v1：FlashInfer（SM100/103/120/121，CuTe DSL）和 FreeToken（Triton，SM80 起均可）。
NSA：XunhaoLai/native-sparse-attention-triton，滑窗用 FlashAttention-2，
未安装 flash_attn 时退回 FlexAttention 滑窗（Windows 原生环境常见）。
"""

import math

import torch
import torch.nn.functional as F

from operators import msa_attention_from_blocks, msa_selected_blocks


MSA_BLOCK = 128
MSA_TOPK = 16


def sort_padded(blocks, block_count):
    """把 [G, T, K] 的块号升序排列，-1 放到末尾，与参考实现的 ABI 一致。"""
    blocks = blocks.to(torch.int32)
    filled = blocks.masked_fill(blocks < 0, block_count).sort(dim=-1).values
    return filled.masked_fill(filled == block_count, -1).contiguous()


def check_blocks(blocks, length, groups, topk=MSA_TOPK, block=MSA_BLOCK):
    """检查选块合法：形状、无未来块、保留当前块、无重复、个数等于 min(topk, 可见块数)。"""
    if blocks.shape != (groups, length, topk) or blocks.dtype != torch.int32:
        raise RuntimeError(f"Unexpected block tensor: {tuple(blocks.shape)}, {blocks.dtype}")
    current = (torch.arange(length, device=blocks.device, dtype=torch.int32) // block)[None, :, None]
    valid = blocks >= 0
    expected = (current[..., 0] + 1).clamp_max(topk).expand(groups, -1)
    duplicate = (blocks[..., 1:] == blocks[..., :-1]) & valid[..., 1:]
    if ((blocks < -1).any() or (blocks > current).any() or not (blocks == current).any(-1).all()
            or duplicate.any() or not (valid.sum(-1) == expected).all()):
        raise RuntimeError("Native MSA selected invalid, duplicate or missing blocks.")


class NativeMSA:
    """公共流程：select() 产出 [G, T, K] 块号，attend() 执行主 attention。

    select() 的输出是各后端 top-k kernel 的原始结果：FlashInfer 为升序，FreeToken 按分数排列，
    -1 都在末尾。完整流程 forward() 把这份原始块表直接交给 attend()，不经过排序。
    """

    def __init__(self, q, k, v, index_q, index_k, chunk):
        self.q, self.k, self.v = q, k, v
        self.index_q, self.index_k, self.chunk = index_q, index_k, chunk

    def forward(self):
        return self.attend(self.select())

    def canonical(self, raw):
        """把原始块表整理成升序、-1 在末尾的形式，并做合法性检查。

        选块合法性（无未来块、含当前块、无重复、个数正确）始终检查，不合法直接报错，
        因为非法索引可能让 kernel 越界。
        """
        blocks = sort_padded(raw, math.ceil(len(self.k) / MSA_BLOCK))
        check_blocks(blocks, len(self.q), self.k.shape[1])
        return blocks

    def selection(self):
        """本后端选出的块表，升序、-1 在末尾，并做合法性检查。"""
        return self.canonical(self.select())

    def check_attention(self, blocks, tol=(0.03, 0.03), native_blocks=None):
        """主 attention 与参考实现在同一组块上的 (最大误差, 是否在容差内)。

        blocks 是升序块表，参考实现用它。原生 kernel 默认也消费它（固定索引行的计时路径）；
        给出 native_blocks 时改为消费那份块表，用来核对完整流程里未排序的原始块表。
        """
        reference = msa_attention_from_blocks(self.q, self.k, self.v, blocks, self.chunk, MSA_BLOCK).float()
        native = self.attend(blocks if native_blocks is None else native_blocks).float()
        error = (native - reference).abs().max().item()
        return error, bool(torch.allclose(native, reference, rtol=tol[0], atol=tol[1]))

    def agreement(self, blocks):
        """块表与参考选块完全一致的 (组, query) 比例。"""
        expected = msa_selected_blocks(self.index_q, self.index_k, self.chunk, MSA_BLOCK, MSA_TOPK)
        return (expected == blocks).all(-1).float().mean().item()

    def verify(self, check=True, tol=(0.03, 0.03)):
        """计时外核对完整流程，返回 (升序块号, 最大误差, 是否在容差内, 选块一致率)。

        核对的就是完整流程计时走的路径 attend(select())：对 select() 的原始块表直接调用 attend，
        再与参考实现在同一组块上的输出对照。先排序再送入 attend 的话，只能证明排序后的块表可用，
        证明不了主算子能正确消费 top-k kernel 的原始输出。
        返回的升序块表供固定索引行共享。check=False 时跳过 PyTorch 参考计算，后三项为 None。
        """
        raw = self.select()
        blocks = self.canonical(raw)
        if not check:
            return blocks, None, None, None
        error, passed = self.check_attention(blocks, tol, native_blocks=raw)
        return blocks, error, passed, self.agreement(blocks)


class FlashInferMSA(NativeMSA):
    """FlashInfer msa_ops：proxy score → top-k → sparse attention。proxy score 仅 SM120/121。"""

    def __init__(self, q, k, v, index_q, index_k, chunk):
        super().__init__(q, k, v, index_q, index_k, chunk)
        if q.device.type != "cuda" or torch.cuda.get_device_capability(q.device) not in ((12, 0), (12, 1)):
            raise ValueError("FlashInfer MSA proxy score targets SM120/SM121 (RTX 50 series).")
        if q.dtype not in (torch.bfloat16, torch.float16) or q.shape[-1] != 128 or index_q.shape[-1] != 128:
            raise ValueError("Use BF16/FP16 and set both head-dim and index-dim to 128.")
        if len(q) < MSA_BLOCK * MSA_TOPK or 64 % (q.shape[1] // k.shape[1]):
            raise ValueError("Use at least 2048 tokens and a GQA group size dividing 64.")
        try:
            from flashinfer.msa_ops import msa_proxy_score, msa_sparse_attention, msa_topk_select
        except ImportError as exc:
            raise RuntimeError("Install FlashInfer with its SM120 MSA dependencies (Linux/WSL).") from exc
        # 索引 Q 每组一头，索引 K 所有组共享一头。
        self.flash_index_k = index_k[:, None, :]
        self.cu = torch.tensor([0, len(q)], device=q.device, dtype=torch.int32)
        self.valid_blocks = torch.arange(len(q), device=q.device, dtype=torch.int32) // MSA_BLOCK + 1
        self.proxy, self.topk, self.sparse = msa_proxy_score, msa_topk_select, msa_sparse_attention

    def select(self):
        scores = self.proxy(
            self.index_q, self.flash_index_k, self.cu, self.cu,
            causal=True, max_seqlen_q=len(self.q),
            max_k_tiles=(len(self.k) + MSA_BLOCK - 1) // MSA_BLOCK, reduce_heads=False,
        )
        # 每个 query 强制保留自己的当前块。上游 Top-K 返回 [T, G, K]。
        picks = self.topk(scores, MSA_TOPK, num_valid_pages=self.valid_blocks, force_end_blocks=1)
        return picks.transpose(0, 1).contiguous()

    def attend(self, blocks):
        # 主算子的 ABI 是 [G, T, K] int32，合法块升序，末尾用 -1 填充。
        return self.sparse(self.q, self.k, self.v, blocks, self.cu, self.cu, causal=True)


class FreeTokenMSA(NativeMSA):
    """FreeToken 的 MiniMax-M3 Triton kernel（移植自 vLLM）：block-max 打分、bitonic top-k、GQA 稀疏 attention。

    按论文 v1 设 init_blocks=0、local_blocks=1，只强制保留当前块。KV 按连续行存放，
    block_rows[b] = b*128。打分 kernel 不做越界 mask，索引 K 需补零到 128 的整数倍。
    """

    def __init__(self, q, k, v, index_q, index_k, chunk):
        super().__init__(q, k, v, index_q, index_k, chunk)
        if q.device.type != "cuda" or q.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("FreeToken MSA requires CUDA BF16/FP16.")
        dims = (q.shape[-1], index_q.shape[-1])
        if any(d < 16 or d & (d - 1) for d in dims):
            raise ValueError("FreeToken MSA needs power-of-two head-dim and index-dim >= 16.")
        try:
            from freetoken.kernel.triton.minimax_m3_sparse import (
                m3_index_score_prefill, m3_index_topk_prefill, m3_sparse_attn_prefill)
        except ImportError as exc:
            raise RuntimeError("Clone FlashML-org/FreeToken and add its python/ directory to PYTHONPATH.") from exc
        length, device = len(q), q.device
        blocks = math.ceil(length / MSA_BLOCK)
        self.index_rows = F.pad(index_k, (0, 0, 0, blocks * MSA_BLOCK - length)).contiguous()
        self.block_rows = (torch.arange(blocks, device=device, dtype=torch.int32) * MSA_BLOCK)[None]
        self.cu = torch.tensor([0, length], device=device, dtype=torch.int32)
        self.seq = torch.tensor([length], device=device, dtype=torch.int32)
        self.prefix = torch.zeros(1, device=device, dtype=torch.int32)
        self.out = torch.empty_like(q)
        self.score_fn, self.topk_fn, self.attn_fn = m3_index_score_prefill, m3_index_topk_prefill, m3_sparse_attn_prefill

    def select(self):
        n = len(self.q)
        score = self.score_fn(self.index_q.contiguous(), self.index_rows, self.block_rows,
                              self.cu, self.seq, self.prefix, n, n)
        return self.topk_fn(score, self.cu, self.prefix, n, MSA_TOPK, 0, 1)

    def attend(self, blocks):
        self.attn_fn(self.q, self.k, self.v, blocks, self.block_rows, self.cu, self.seq, self.prefix,
                     len(self.q), self.q.shape[-1] ** -0.5, self.out)
        return self.out


def _sliding_window(q, k, v, window, cu):
    """FA2 滑窗；没有 flash_attn 时用 FlexAttention 的滑窗 block mask。"""
    length = len(q)
    try:
        from flash_attn import flash_attn_varlen_func
        return lambda: flash_attn_varlen_func(q, k, v, cu, cu, length, length,
                                              causal=True, window_size=(window - 1, 0)), "fa2"
    except ImportError:
        from flex_backends import FlexCase, block_mask
        mask = block_mask(lambda b, h, qi, ki: (ki <= qi) & (qi - ki < window), length, None, q.device, 128)
        return FlexCase(q, k, v, mask), "flex"


class TritonNSA:
    """公开 NSA Triton 的压缩、选块、主 attention 和滑窗。

    调用对象本身是计时用的完整单层前向。run() 同时返回上游选出的块表 [G, T, K]
    （int32、升序、-1 填充），benchmark 把它交给参考实现做同索引对照。
    """

    def __init__(self, q, k, v, gates, weight_k, weight_v, window, topk):
        if q.device.type != "cuda" or q.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("The Triton NSA backend requires CUDA BF16/FP16.")
        if len(q) < 32 or q.shape[-1] not in (64, 128):
            raise ValueError("The Triton NSA adapter expects length >= 32 and head-dim 64 or 128.")
        try:
            from native_sparse_attention.ops import compressed_attention, linear_compress, topk_sparse_attention
        except ImportError as exc:
            raise RuntimeError("Install the pinned native-sparse-attention-triton repository first.") from exc
        self.compress, self.compressed_attention, self.sparse = linear_compress, compressed_attention, topk_sparse_attention
        length, groups, dim = k.shape
        self.q, self.k, self.v, self.gates, self.topk = q, k, v, gates, topk
        self.cu = torch.tensor([0, length], device=q.device, dtype=torch.int32)
        # 台架中所有 KV 组共享同一份随机 W。扩展到公开 linear_compress 的参数布局。
        self.wk = weight_k.reshape(32 * dim, dim)[None].expand(groups, -1, -1).contiguous()
        self.wv = weight_v.reshape(32 * dim, dim)[None].expand(groups, -1, -1).contiguous()
        self.compressed_length = (length - 32) // 16 + 1
        self.sliding, self.sliding_name = _sliding_window(q, k, v, window, self.cu)

    def run(self):
        ck, ccu = self.compress(self.k, self.wk, self.cu, 32, 16, None)
        cv, _ = self.compress(self.v, self.wv, self.cu, 32, 16, None)
        # 与参考路径匹配，用 GELU 模拟非线性的压缩映射。
        ck, cv = F.gelu(ck), F.gelu(cv)
        compressed, picks = self.compressed_attention(
            self.q, ck, cv, 32, 16, 64, self.topk, self.cu, ccu,
            max_seqlen_q=len(self.q), max_seqlen_k=self.compressed_length, init_blocks=1, local_blocks=2,
        )
        selected = self.sparse(self.q, self.k, self.v, picks, 64, self.cu)
        output = (compressed * self.gates[..., 0, None] + selected * self.gates[..., 1, None]
                  + self.sliding() * self.gates[..., 2, None])
        return output, picks

    def __call__(self):
        return self.run()[0]


def make_triton_nsa(q, k, v, gates, weight_k, weight_v, window, topk):
    """把公开 NSA Triton 的压缩、选块、主 attention 和滑窗串起来。滑窗后端名在返回对象的 sliding_name 上。"""
    return TritonNSA(q, k, v, gates, weight_k, weight_v, window, topk)
