"""Run the upstream Transformers BigBird operator with preprojected MHA inputs."""
import argparse
import csv
from pathlib import Path

import torch
from transformers import BigBirdConfig, __version__ as transformers_version
from transformers.models.big_bird.modeling_big_bird import BigBirdBlockSparseAttention, BigBirdModel

from benchmark import measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    parser.add_argument("--length", type=int, default=1024)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--random-blocks", type=int, default=3)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("results/bigbird_upstream.csv"))
    args = parser.parse_args()
    length, block = args.length, args.block_size
    if min(length, block, args.heads, args.head_dim, args.repeat) < 1 or args.random_blocks < 1:
        parser.error("sizes and repeat must be positive")
    if length % block or length <= (5 + 2 * args.random_blocks) * block:
        parser.error("length must be block-aligned and larger than the upstream sparse threshold")
    device = torch.device(args.device)
    config = BigBirdConfig(hidden_size=args.heads * args.head_dim, num_attention_heads=args.heads,
                           block_size=block, num_random_blocks=args.random_blocks,
                           attention_probs_dropout_prob=0.0)
    # Transformers uses the training flag for sampling random connections. Seed is fixed
    # and inference_mode below disables the autograd graph. This path times the operator.
    op = BigBirdBlockSparseAttention(config, seed=123).train()
    rng = torch.Generator().manual_seed(123)
    shape = (1, args.heads, length, args.head_dim)
    dtype = torch.bfloat16 if args.device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    q, k, v = [torch.randn(shape, generator=rng).to(device=device, dtype=dtype) for _ in range(3)]
    mask = torch.ones((1, length), device=device, dtype=dtype)
    blocked, band, from_mask, to_mask = BigBirdModel.create_masks_for_block_sparse_attn(mask, block)

    def forward():
        # The upstream method also constructs dense attention-probability diagnostics.
        output, _ = op.bigbird_block_sparse_attention(
            q, k, v, band, from_mask, to_mask, blocked, blocked,
            args.heads, args.random_blocks, args.head_dim, block, block, 1,
            length, length, seed=123, plan_from_length=None, plan_num_rand_blocks=None)
        return output

    with torch.inference_mode():
        output = forward()
        if output.shape != (1, length, args.heads, args.head_dim) or not torch.isfinite(output).all().item():
            raise RuntimeError(f"Invalid upstream output: shape {output.shape}")
        del output
        median, p95, peak, times = measure(forward, device, 3, args.repeat)
    row = dict(implementation="transformers_bigbird", transformers=transformers_version,
               device=torch.cuda.get_device_name() if device.type == "cuda" else args.device,
               length=length, heads=args.heads, head_dim=args.head_dim, block=block,
               random_blocks=args.random_blocks, dtype=str(dtype), samples=args.repeat,
               median_ms=median, p95_ms=p95, min_ms=min(times), max_ms=max(times),
               peak_cuda_extra_mib=peak, samples_ms=" ".join(f"{t:.5f}" for t in times))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    print(f"Upstream BigBird {transformers_version}: {length} tokens, {median:.3f} ms, {args.out}")


if __name__ == "__main__":
    main()
