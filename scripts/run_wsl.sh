#!/usr/bin/env bash
# WSL2 / Linux 上的原生稀疏 kernel：NSA Triton、MSA FlashInfer（仅 SM120）、MSA FreeToken、Dense FA2。
# 在 sparse_attention_lab 目录执行：  bash scripts/run_wsl.sh 5070ti
# 依赖安装见 README「环境准备」。没有装的后端会被自动跳过。
# 显存或内存不足时：  MAX_LENGTH=16384 TORCH_MAX_LENGTH=8192 bash scripts/run_wsl.sh 4060
set -euo pipefail
TAG=${1:?usage: run_wsl.sh <tag>}
MAX=${MAX_LENGTH:-32768}
TORCH_MAX=${TORCH_MAX_LENGTH:-16384}
# 用 if 而不是 `[ ... ] && echo`：后者在最后一个长度被过滤掉时返回非零，set -e 会让脚本静默退出。
LENGTHS=""
for n in 4096 8192 16384 32768; do
  if [ "$n" -le "$MAX" ]; then LENGTHS="$LENGTHS $n"; fi
done
if [ -z "$LENGTHS" ]; then
  echo "MAX_LENGTH=$MAX 小于最短的 4096，没有可跑的长度" >&2
  exit 1
fi

has() { python -c "import $1" 2>/dev/null; }
CAP=$(python -c "import torch; print('%d%d' % torch.cuda.get_device_capability())")
python -m unittest test_operators test_backends

IMPLS="torch flex"
if has native_sparse_attention.ops; then IMPLS="$IMPLS nsa-triton"; fi
if has freetoken.kernel.triton.minimax_m3_sparse; then IMPLS="$IMPLS msa-freetoken"; fi
DENSE=sdpa
if has flash_attn; then DENSE=flash2; fi
echo "impls: $IMPLS, dense: $DENSE, sm$CAP, lengths:$LENGTHS"

# 只把本次成功生成的 CSV 交给绘图。不用 results/${TAG}_wsl_*.csv 通配：同一标签重跑时，
# 如果这次跳过了某一步（例如 FlashInfer 没装），上一次留下的 CSV 会被一起画进新图。
STARTED=$(mktemp)
trap 'rm -f "$STARTED"' EXIT
CSVS=()

# 默认形状（head_dim 64、index_dim 32）：NSA、FreeToken MSA 与 Flex 的同表对比。
python benchmark.py --device cuda --suite causal --impls $IMPLS --dense-backend $DENSE \
    --torch-max-length "$TORCH_MAX" --lengths $LENGTHS --out "results/${TAG}_wsl_causal.csv"
CSVS+=("results/${TAG}_wsl_causal.csv")

# FlashInfer MSA 只在 SM120/121 上有 proxy score，且要求 head_dim = index_dim = 128。
if [ "$CAP" = "120" ] || [ "$CAP" = "121" ]; then
  if has flashinfer.msa_ops; then
    MSA_IMPLS="torch msa-flashinfer"
    if has freetoken.kernel.triton.minimax_m3_sparse; then MSA_IMPLS="$MSA_IMPLS msa-freetoken"; fi
    python benchmark.py --device cuda --suite causal --methods dense minimax-msa --impls $MSA_IMPLS \
        --head-dim 128 --index-dim 128 --dense-backend $DENSE --torch-max-length "$TORCH_MAX" \
        --lengths $LENGTHS --out "results/${TAG}_wsl_msa128.csv"
    CSVS+=("results/${TAG}_wsl_msa128.csv")
  fi
fi

# 图在 figures/${TAG}_wsl/，手动绘图用的数据表在 figures/${TAG}_wsl/data/，逐次采样在 results/raw/。
python plot_results.py "${CSVS[@]}" --out "figures/${TAG}_wsl"

# 同一标签下不是本次生成的文件不删除，只列出来，避免和这次的结果混在一起看。
STALE=$( { find results -maxdepth 1 -name "${TAG}_wsl_*.csv" ! -newer "$STARTED"
           find results/raw -maxdepth 1 -name "${TAG}_wsl_*" ! -newer "$STARTED" 2>/dev/null
           find "figures/${TAG}_wsl" -type f ! -newer "$STARTED"; } | sort || true )
if [ -n "$STALE" ]; then
  echo "注意：以下文件来自之前的运行，本次没有重新生成，也没有参与本次绘图：" >&2
  echo "$STALE" | sed 's/^/  /' >&2
fi
