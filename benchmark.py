"""Run the five mechanisms in PPT order using identical synthetic layer inputs.

实现（--impls）：
  torch          PyTorch gather + einsum 参考实现（operators.py），语义基准。
  flex           FlexAttention 融合 kernel：Dense、Sparse Transformer、BigBird、ACC-ViT。
  nsa-triton     NSA 公开 Triton kernel（压缩、选块、稀疏 attention）+ FA2/Flex 滑窗。
  msa-flashinfer MiniMax MSA v1 的 FlashInfer SM120 kernel（RTX 50 系列，Linux/WSL）。
  msa-freetoken  MiniMax MSA v1 的 FreeToken Triton kernel（RTX 40/50 均可）。
每个硬件 kernel 在计时外与 torch 参考实现做数值对照，结果写入 max_abs_vs_reference 与 check_passed。
除汇总 CSV 外，每次计时的原始采样写入 <out 目录>/raw/<名字>_samples.csv，运行环境与参数写入
<out 目录>/raw/<名字>_meta.json，方便事后重新统计和手动绘图。
"""
import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import time
from functools import partial

import torch
import torch.nn.functional as F

from operators import acc_vit, acc_vit_plan, bigbird_plan, causal_plan, msa, nsa, run_fixed, sparse_transformer_plan

IMPLS = ["torch", "flex", "nsa-triton", "msa-flashinfer", "msa-freetoken"]
METHODS = ["dense", "sparse-transformer", "bigbird", "acc-vit", "nsa", "minimax-msa"]


@dataclass
class Case:
    method: str
    variant: str
    port: str
    operation: object
    mean_attention_kv: float
    mean_index_scores_per_group: float = 0.0
    scope: str = "preprojected_layer_attention"
    block_density: float | None = None       # 所有 attention 调用遍历的 tile 面积之和 / L²
    max_abs: float | None = None             # 与参考实现的最大绝对误差
    check_scope: str = ""                    # same_mask（固定图样）/ same_indices（MSA、NSA 用同一份块表）
    check_passed: bool | None = None         # 在容差内为 True；未做对照时为 None
    selection_agreement: float | None = None  # 原生选块与参考选块完全一致的比例
    local_density: float | None = None       # 仅 flex_factorized：局部分支单独的 tile 密度
    index_source: str = ""                   # 仅原生 MSA：块表由哪个后端选出


def mean_kv(plans, length):
    return sum(float(plan.visible.sum().item()) / plan.visible.shape[1] for plan in plans) / length


def tolerance(args, dtype):
    """数值对照的判定容差。bf16/fp16 与 MSA 原有断言一致，fp32 留出 TF32 的余量。"""
    default = 2e-3 if dtype == torch.float32 else 3e-2
    return (default if args.check_rtol is None else args.check_rtol,
            default if args.check_atol is None else args.check_atol)


def compare(native, reference, tol, judge=True):
    """返回 Case 的对照字段。judge=False 用于端到端口径，只记录误差不判定。"""
    a, b = native().float(), reference().float()
    passed = bool(torch.allclose(a, b, rtol=tol[0], atol=tol[1])) if judge else None
    return dict(max_abs=(a - b).abs().max().item(), check_passed=passed)


def check_nsa(native, reference, tol):
    """NSA 硬件 kernel 的同索引对照。

    原生 kernel 与参考实现各自从压缩分支得到选块，bf16 下分数接近的块可能排序不同。
    所以先取原生 kernel 的块表，让参考实现消费同一份块表，再逐元素比较完整单层输出并判定。
    选块本身是否一致单独记在 selection_agreement，不计入 check_passed。
    """
    output, picks = native.run()
    same_indices = reference(picks=picks).float()
    output = output.float()
    _, expected = reference(return_picks=True)
    width = max(picks.shape[-1], expected.shape[-1])
    picks, expected = [F.pad(x.to(torch.int32), (0, width - x.shape[-1]), value=-1) for x in (picks, expected)]
    return dict(max_abs=(output - same_indices).abs().max().item(),
                check_passed=bool(torch.allclose(output, same_indices, rtol=tol[0], atol=tol[1])),
                selection_agreement=(expected == picks).all(-1).float().mean().item())


def sparse_transformer_kv(length, span, tail, mode):
    """逻辑可见 KV 数的解析式，与 mean_kv(sparse_transformer_plan(...)) 相同，但不构造逐 token 索引表。

    只是统计量，在 CPU 上用 int64 计数（MPS 不支持 float64），最后在 Python 里做除法。
    """
    i = torch.arange(length, dtype=torch.int64)
    if mode == "strided":
        per_query = torch.clamp(i + 1, max=span) + i // span
    else:
        per_query = i % span + 1 + (i // span) * tail
    return per_query.sum().item() / length


def make_cases(args, length, device, dtype, suite):
    # CPU RNG gives exactly the same synthetic inputs to each device and method.
    gen = torch.Generator().manual_seed(args.seed)
    heads, groups, dim = args.heads, args.kv_heads, args.head_dim

    def sample(*shape):
        return torch.randn(shape, generator=gen).to(device=device, dtype=dtype)

    q = sample(length, heads, dim)
    k, v = sample(length, groups, dim), sample(length, groups, dim)
    causal = suite != "vision"
    methods = set(args.methods or METHODS)
    impls = set(args.impls)
    run_torch = "torch" in impls and length <= args.torch_max_length
    check = length <= args.check_max_length
    # 参考实现的索引表只在需要参考计时或数值对照时才构造，32K 时可省下 GiB 级显存。
    need_reference = run_torch or check
    tol = tolerance(args, dtype)

    def checked(op, reference, scope="same_mask"):
        fields = dict(check_scope=scope)
        if check:
            fields.update(compare(op, reference, tol, judge=scope != "end_to_end"))
        return fields

    flex = None
    if "flex" in impls:
        import flex_backends as flex

    if "dense" in methods:
        if args.dense_backend == "flash2":
            from flash_attn import flash_attn_func
            dense = lambda: flash_attn_func(q[None], k[None], v[None], causal=causal)[0]
        else:
            # Match the same preprojected Q/K/V. Replicate the heads before timing.
            qh = q.transpose(0, 1).unsqueeze(0)
            kh = k.repeat_interleave(heads // groups, dim=1).transpose(0, 1).unsqueeze(0)
            vh = v.repeat_interleave(heads // groups, dim=1).transpose(0, 1).unsqueeze(0)
            dense = lambda: F.scaled_dot_product_attention(qh, kh, vh, is_causal=causal)[0].transpose(0, 1)
        dense_kv = (length + 1) / 2 if causal else length
        yield Case("dense", args.dense_backend, "dense_baseline", dense, dense_kv)
        if flex:
            op, dn = flex.dense_flex(q, k, v, causal, args.flex_block)
            yield Case("dense", "flex", "flex_attention", op, dense_kv, block_density=dn,
                       **checked(op, dense))

    if causal and "sparse-transformer" in methods:
        for variant in ("strided", "fixed"):
            work = sparse_transformer_kv(length, args.local_span, args.fixed_tail, variant)
            reference = None
            if need_reference:
                plan = sparse_transformer_plan(length, device, args.local_span, args.fixed_tail, variant)
                reference = partial(run_fixed, q, k, v, [plan], args.chunk, "single")
            if run_torch:
                yield Case("sparse-transformer", variant, "pytorch_port", reference, work)
            if flex:
                op, dn = flex.sparse_transformer_flex(q, k, v, args.local_span, args.fixed_tail,
                                                      variant, args.flex_block)
                yield Case("sparse-transformer", variant, "flex_attention", op, work, block_density=dn,
                           **checked(op, reference))
                if length % args.local_span == 0:
                    # 拆成 KV 不相交的两路稠密分支再按 LSE 合并，见 SparseTransformerFactorized。
                    op = flex.SparseTransformerFactorized(q, k, v, args.local_span, args.fixed_tail,
                                                          variant, args.flex_block)
                    yield Case("sparse-transformer", variant, "flex_factorized", op, work,
                               block_density=op.density, local_density=op.local_density,
                               **checked(op, reference))

    if suite in ("comparison", "vision") and "bigbird" in methods:
        plan = bigbird_plan(length, groups, device, args.bigbird_block, args.random_blocks, causal, args.seed)
        reference = partial(run_fixed, q, k, v, plan, args.chunk, "disjoint_rows")
        variant = "causal-adapter" if causal else "bidirectional"
        work = mean_kv(plan, length)
        if run_torch:
            yield Case("bigbird", variant, "pytorch_port", reference, work)
        if flex:
            op, dn = flex.bigbird_flex(q, k, v, plan, groups, args.bigbird_block, causal, args.flex_block)
            yield Case("bigbird", variant, "flex_attention", op, work, block_density=dn,
                       **checked(op, reference))

    if suite in ("comparison", "vision") and "acc-vit" in methods:
        side = math.isqrt(length)
        gen.manual_seed(args.seed + 1)
        branches = len(args.dilations)
        offsets = 2 * args.vision_window - 1
        relative_bias = 0.02 * sample(branches, heads, offsets, offsets)
        gate_weight = sample(branches * dim, dim) / dim**0.5
        gate_bias = sample(branches * dim)
        variant = "raster-causal-adapter" if causal else "2d-bidirectional"
        # 每个 query 在每个 dilation 分支看到自己窗口内的 w² 个 token（因果时只看栅格序更早的）。
        window_area = args.vision_window ** 2
        work = len(args.dilations) * ((window_area + 1) / 2 if causal else window_area)
        reference = None
        if need_reference:
            plan = acc_vit_plan(side, args.vision_window, args.dilations, device, causal, relative_bias)
            reference = partial(acc_vit, q, k, v, plan, args.chunk, gate_weight, gate_bias)
        if run_torch:
            yield Case("acc-vit", variant, "attention_reimplementation", reference, work)
        if flex:
            op = flex.AccVitFlex(q, k, v, side, args.vision_window, args.dilations, causal,
                                 relative_bias, gate_weight, gate_bias, args.flex_block)
            yield Case("acc-vit", variant, "flex_attention", op, work, block_density=op.density,
                       **checked(op, reference))
            op = flex.AccVitWindowSDPA(q, k, v, side, args.vision_window, args.dilations, causal,
                                       relative_bias, gate_weight, gate_bias)
            yield Case("acc-vit", variant, "window_sdpa", op, work, block_density=op.density,
                       **checked(op, reference))

    if causal and "nsa" in methods:
        gen.manual_seed(args.seed + 2)
        nsa_gates = sample(length, heads, 3).sigmoid()
        wk, wv = [sample(32, dim, dim) / (32 * dim) ** 0.5 for _ in range(2)]
        work = sum(min(args.nsa_window, i + 1) + max(0, (i + 1 - 32) // 16 + 1)
                   + selected_kv(i, 64, args.nsa_topk) for i in range(length)) / length
        reference = None
        if need_reference:
            pos = torch.arange(length, device=device)
            sliding = causal_plan(pos[:, None] - torch.arange(min(args.nsa_window, length), device=device),
                                  pos, length)
            reference = partial(nsa, q, k, v, sliding, nsa_gates, wk, wv, args.chunk, top_blocks=args.nsa_topk)
        if run_torch:
            yield Case("nsa", "cmp32-stride16-slc64", "pytorch_port", reference, work)
        if "nsa-triton" in impls:
            import native_backends as nb
            op = nb.make_triton_nsa(q, k, v, nsa_gates, wk, wv, args.nsa_window, args.nsa_topk)
            # 参考实现消费原生 kernel 的块表后逐元素对照并判定；选块一致率另记。
            fields = dict(check_scope="same_indices")
            if check:
                fields.update(check_nsa(op, reference, tol))
            yield Case("nsa", "cmp32-stride16-slc64", f"upstream_triton+{op.sliding_name}", op, work, **fields)

    if causal and "minimax-msa" in methods:
        gen.manual_seed(args.seed + 3)
        index_q = sample(length, groups, args.index_dim)
        index_k = sample(length, args.index_dim)
        work = sum(selected_kv(i, args.msa_block, args.msa_topk) for i in range(length)) / length
        if run_torch:
            yield Case("minimax-msa", "v1-block-max", "paper_reimplementation",
                       partial(msa, q, k, v, index_q, index_k, args.chunk,
                               block_size=args.msa_block, top_blocks=args.msa_topk), work, (length + 1) / 2)
        natives = []
        # FreeToken 两台卡都能跑，排在前面，由它提供共享块表，两台设备的口径因此一致。
        for impl in ("msa-freetoken", "msa-flashinfer"):
            if impl in impls:
                import native_backends as nb
                cls = nb.FlashInferMSA if impl == "msa-flashinfer" else nb.FreeTokenMSA
                port = impl.replace("msa-", "") + ("_sm12x" if impl == "msa-flashinfer" else "_triton")
                natives.append((port, cls(q, k, v, index_q, index_k, args.chunk)))
        # 完整单层：每个后端用自己的打分和 top-k。选块合法性始终检查。
        # 数值对照核对的是计时路径 attend(select()) 本身：主算子直接消费 top-k 的原始块表（不排序），
        # 参考实现在同一组块上计算。选块一致率另记。两者只在 check 时运行参考实现。
        shared = shared_source = None
        for port, native in natives:
            own, error, passed, agreement = native.verify(check, tol)
            if shared is None:
                shared, shared_source = own, port
            yield Case("minimax-msa", "v1-block-max", port, native.forward, work, (length + 1) / 2,
                       max_abs=error, check_passed=passed, check_scope="same_indices",
                       selection_agreement=agreement, index_source=port)
        # 固定索引：所有后端消费同一份升序块表，KV 访问模式相同，只比较主 attention 的调度。
        # 这一行的计时路径是 attend(shared)，所以每个后端（包括提供块表的那个）都单独在 shared 上对照，
        # 不沿用完整流程那一行的结果。
        for port, native in natives:
            error, passed = native.check_attention(shared, tol) if check else (None, None)
            yield Case("minimax-msa", "v1-block-max", port, partial(native.attend, shared), work,
                       scope="attention_with_precomputed_indices", max_abs=error, check_passed=passed,
                       check_scope="same_indices", index_source=shared_source)


def selected_kv(position, block_size, top_blocks):
    # Current block is selected. Earlier selected blocks each contribute a full block.
    older_blocks, current_offset = divmod(position, block_size)
    return min(older_blocks, top_blocks - 1) * block_size + current_offset + 1


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def measure(operation, device, warmup, repeat):
    """CUDA 用 Event 计 GPU 时间（排除 Python 端排队前的开销），其他设备用 wall-clock。"""
    for _ in range(warmup):
        operation()
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        start_bytes = torch.cuda.memory_allocated(device)
    times = []
    for _ in range(repeat):
        if device.type == "cuda":
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            operation()
            stop.record()
            stop.synchronize()
            times.append(start.elapsed_time(stop))
        else:
            started = time.perf_counter()
            operation()
            sync(device)
            times.append((time.perf_counter() - started) * 1000)
    peak = ((torch.cuda.max_memory_allocated(device) - start_bytes) / 2**20
            if device.type == "cuda" else None)
    p95 = sorted(times)[math.ceil(0.95 * len(times)) - 1]
    return statistics.median(times), p95, peak, times


def raw_paths(out):
    """逐次采样与运行元信息放在 CSV 旁边的 raw/ 目录里，不会被 results/*.csv 的通配符扫到。"""
    folder = out.parent / "raw"
    return folder / f"{out.stem}_samples.csv", folder / f"{out.stem}_meta.json"


def run_metadata(args, device, device_name, dtype_name):
    """记录复现这份 CSV 所需的环境与参数。"""
    meta = dict(
        created=datetime.now().astimezone().isoformat(timespec="seconds"),
        command=" ".join(sys.argv), python=platform.python_version(), platform=platform.platform(),
        torch=torch.__version__, cuda_runtime=torch.version.cuda, device=device_name, dtype=dtype_name,
        args={key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()},
    )
    if device.type == "cuda":
        major, minor = torch.cuda.get_device_capability(device)
        meta.update(compute_capability=f"sm{major}{minor}",
                    gpu_memory_gib=round(torch.cuda.get_device_properties(device).total_memory / 2**30, 2))
    for name in ("triton", "flash_attn", "flashinfer", "transformers"):
        try:
            meta[f"{name}_version"] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return meta


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    p.add_argument("--suite", choices=["comparison", "causal", "vision", "native"], default="comparison")
    p.add_argument("--lengths", type=int, nargs="+", default=[1024, 4096])
    p.add_argument("--dtype", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    p.add_argument("--impls", nargs="+", choices=IMPLS, default=["torch"])
    p.add_argument("--dense-backend", choices=["sdpa", "flash2"], default="sdpa")
    p.add_argument("--methods", nargs="+", choices=METHODS)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--head-dim", type=int, default=64)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeat", type=int, default=30)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--torch-max-length", type=int, default=16384,
                   help="Skip timing the slow PyTorch gather reference above this length.")
    p.add_argument("--check-max-length", type=int, default=8192,
                   help="Compare kernels with the reference up to this length.")
    p.add_argument("--check-rtol", type=float, help="Override the pass/fail rtol (default 3e-2 bf16/fp16, 2e-3 fp32).")
    p.add_argument("--check-atol", type=float, help="Override the pass/fail atol.")
    p.add_argument("--flex-block", type=int, default=128, help="FlexAttention BlockMask tile size.")
    p.add_argument("--local-span", type=int, default=128)
    p.add_argument("--fixed-tail", type=int, default=16)
    p.add_argument("--bigbird-block", type=int, default=64)
    p.add_argument("--random-blocks", type=int, default=3)
    p.add_argument("--vision-window", type=int, default=4)
    p.add_argument("--dilations", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--nsa-topk", type=int, default=16)
    p.add_argument("--nsa-window", type=int, default=512)
    p.add_argument("--msa-block", type=int, default=128)
    p.add_argument("--msa-topk", type=int, default=16)
    p.add_argument("--index-dim", type=int, default=32)
    p.add_argument("--out", type=Path, default=Path("results/comparison.csv"))
    a = p.parse_args()
    positives = [a.heads, a.kv_heads, a.head_dim, a.chunk, a.repeat, a.local_span, a.flex_block,
                 a.fixed_tail, a.bigbird_block, a.vision_window, a.nsa_topk, a.nsa_window,
                 a.msa_block, a.msa_topk, a.index_dim, *a.dilations, *a.lengths]
    if min(positives) < 1 or a.heads % a.kv_heads or a.warmup < 0 or a.random_blocks < 0:
        p.error("positive sizes and heads divisible by kv-heads are required")
    if a.fixed_tail > a.local_span or a.nsa_topk < 3:
        p.error("fixed-tail must be <= local-span and NSA top-k must reserve three blocks")
    if "nsa-triton" in a.impls and (a.suite == "vision" or (a.methods and "nsa" not in a.methods)):
        p.error("nsa-triton requires a causal suite containing nsa.")
    msa_native = {"msa-flashinfer", "msa-freetoken"} & set(a.impls)
    if msa_native:
        if a.suite == "vision" or (a.methods and "minimax-msa" not in a.methods):
            p.error("Native MSA requires a causal suite containing minimax-msa.")
        if (a.msa_block, a.msa_topk) != (128, 16):
            p.error("Native MSA kernels are wired for --msa-block 128 --msa-topk 16.")
    if "msa-flashinfer" in a.impls:
        if (a.head_dim, a.index_dim) != (128, 128):
            p.error("FlashInfer MSA requires --head-dim 128 --index-dim 128.")
        if min(a.lengths) < 2048 or 64 % (a.heads // a.kv_heads):
            p.error("FlashInfer MSA requires lengths >= 2048 and a GQA group size dividing 64.")
    if (a.suite != "causal" and (a.methods is None or "acc-vit" in a.methods)
            and any(math.isqrt(n)**2 != n or any(math.isqrt(n) % (a.vision_window*d) for d in a.dilations)
                    for n in a.lengths)):
        p.error("ACC-ViT needs square lengths and image side divisible by window*dilation; try 256 1024 4096 16384")
    return a


def main():
    a = parse_args()
    choice = a.device
    if choice == "auto":
        choice = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(choice)
    dt = a.dtype if a.dtype != "auto" else "bf16" if choice == "cuda" and torch.cuda.is_bf16_supported() else "fp32"
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dt]
    if choice == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA PyTorch is required for --device cuda")
    if choice == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("PyTorch MPS is unavailable")
    if a.dense_backend == "flash2" and (choice != "cuda" or dt == "fp32"):
        raise SystemExit("FlashAttention-2 requires CUDA and BF16 or FP16")
    if set(a.impls) & {"nsa-triton", "msa-flashinfer", "msa-freetoken"} and (choice != "cuda" or dt == "fp32"):
        raise SystemExit("The requested sparse GPU backend requires CUDA and BF16 or FP16.")
    if choice == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    fields = ["suite", "method", "variant", "implementation", "timing_scope", "length", "heads", "kv_heads",
              "head_dim", "dtype", "device", "torch", "cuda_runtime", "seed", "warmup", "samples",
              "timer", "median_ms", "p95_ms", "mean_ms", "std_ms", "min_ms", "max_ms",
              "tokens_per_s", "peak_cuda_extra_mib",
              "mean_attention_kv_per_query_head", "mean_index_scores_per_query_group",
              "block_density", "local_density", "max_abs_vs_reference", "check_scope", "check_passed",
              "selection_agreement", "index_source",
              "chunk", "parameters"]
    sample_fields = ["suite", "method", "variant", "implementation", "timing_scope", "length", "sample", "ms"]
    params = {
        "sparse-transformer": f"span={a.local_span},tail={a.fixed_tail}",
        "bigbird": f"block={a.bigbird_block},random={a.random_blocks}",
        "acc-vit": f"window={a.vision_window},dilations={a.dilations}",
        "nsa": f"cmp=32,stride=16,block=64,topk={a.nsa_topk},window={a.nsa_window}",
        "minimax-msa": f"block={a.msa_block},topk={a.msa_topk},index_dim={a.index_dim}",
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    samples_path, meta_path = raw_paths(a.out)
    samples_path.parent.mkdir(parents=True, exist_ok=True)
    suites = ["causal", "vision"] if a.suite == "native" else [a.suite]
    device_name = torch.cuda.get_device_name(device) if choice == "cuda" else choice
    meta_path.write_text(json.dumps(run_metadata(a, device, device_name, dt), ensure_ascii=False, indent=2),
                         encoding="utf8")
    failed = []
    with torch.inference_mode(), a.out.open("w", newline="", encoding="utf8") as stream, \
            samples_path.open("w", newline="", encoding="utf8") as sample_stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        sample_writer = csv.DictWriter(sample_stream, fieldnames=sample_fields)
        sample_writer.writeheader()
        for suite in suites:
            for length in a.lengths:
                for case in make_cases(a, length, device, dtype, suite):
                    output = case.operation()
                    if output.shape != (length, a.heads, a.head_dim) or not torch.isfinite(output).all().item():
                        raise RuntimeError(f"{case.method}/{case.variant}/{case.port} produced an invalid output")
                    del output
                    median, p95, peak, times = measure(case.operation, device, a.warmup, a.repeat)
                    key = dict(suite=suite, method=case.method, variant=case.variant,
                               implementation=case.port, timing_scope=case.scope, length=length)
                    # 逐次采样单独存一份，后期可以自己算误差棒、画箱线图或换统计量。
                    for index, ms in enumerate(times):
                        sample_writer.writerow(dict(key, sample=index, ms=round(ms, 5)))
                    sample_stream.flush()
                    writer.writerow(dict(key, heads=a.heads,
                        kv_heads=a.kv_heads, head_dim=a.head_dim, dtype=dt, device=device_name,
                        torch=torch.__version__, cuda_runtime=torch.version.cuda, seed=a.seed,
                        warmup=a.warmup, samples=a.repeat,
                        timer="cuda_event" if choice == "cuda" else "wall_clock",
                        median_ms=round(median, 5), p95_ms=round(p95, 5),
                        mean_ms=round(statistics.fmean(times), 5),
                        std_ms=round(statistics.stdev(times), 5) if len(times) > 1 else 0.0,
                        min_ms=round(min(times), 5), max_ms=round(max(times), 5),
                        tokens_per_s=round(length * 1000 / median, 2),
                        peak_cuda_extra_mib=None if peak is None else round(peak, 4),
                        mean_attention_kv_per_query_head=round(case.mean_attention_kv, 4),
                        mean_index_scores_per_query_group=round(case.mean_index_scores_per_group, 4),
                        block_density=None if case.block_density is None else round(case.block_density, 4),
                        local_density=None if case.local_density is None else round(case.local_density, 4),
                        check_passed=case.check_passed,
                        max_abs_vs_reference=None if case.max_abs is None else f"{case.max_abs:.3g}",
                        check_scope=case.check_scope,
                        selection_agreement=(None if case.selection_agreement is None
                                             else round(case.selection_agreement, 4)),
                        index_source=case.index_source,
                        chunk=a.chunk, parameters=params.get(case.method, "")))
                    stream.flush()
                    extra = "" if case.max_abs is None else f"  err={case.max_abs:.2e}"
                    if case.check_passed is False:
                        extra += "  CHECK FAILED"
                        failed.append(f"{suite}/{case.method}/{case.port}/{case.scope} L={length} "
                                      f"err={case.max_abs:.3g}")
                        print(f"WARNING: {case.method}/{case.port} exceeds tolerance at L={length}", flush=True)
                    print(f"{suite:10} {length:6} {case.method:18} {case.variant:22} {case.port:28} "
                          f"{median:9.3f} ms{extra}", flush=True)
    print(f"\nsaved: {a.out} (one row per case), {samples_path} (every timed sample), {meta_path} (run metadata)")
    if failed:
        # 不中止整轮实验；这些行保留在 CSV 里，plot_results.py 默认不画。
        print(f"\n{len(failed)} row(s) failed the numerical check (kept in {a.out}, excluded from plots):")
        for item in failed:
            print("  " + item)


if __name__ == "__main__":
    main()
