#!/usr/bin/env bash
# WSL2 / Linux 上的原生稀疏 kernel：NSA Triton、MSA FlashInfer（仅 SM120）、MSA FreeToken、Dense FA2。
# 在 sparse_attention_lab 目录执行：  bash scripts/run_wsl.sh 5070ti
# 依赖安装见 README「环境准备」。没有装的后端会被自动跳过。
set -euo pipefail
TAG=${1:?usage: run_wsl.sh <tag>}
MAX=${MAX_LENGTH:-32768}
LENGTHS=$(for n in 4096 8192 16384 32768; do [ "$n" -le "$MAX" ] && echo -n "$n "; done)

has() { python -c "import $1" 2>/dev/null; }
CAP=$(python -c "import torch; print('%d%d' % torch.cuda.get_device_capability())")
python -m unittest test_operators test_backends

IMPLS="torch flex"
has native_sparse_attention.ops && IMPLS="$IMPLS nsa-triton"
has freetoken.kernel.triton.minimax_m3_sparse && IMPLS="$IMPLS msa-freetoken"
DENSE=sdpa
has flash_attn && DENSE=flash2
echo "impls: $IMPLS, dense: $DENSE, sm$CAP"

# 默认形状（head_dim 64、index_dim 32）：NSA、FreeToken MSA 与 Flex 的同表对比。
python benchmark.py --device cuda --suite causal --impls $IMPLS --dense-backend $DENSE \
    --lengths $LENGTHS --out "results/${TAG}_wsl_causal.csv"

# FlashInfer MSA 只在 SM120/121 上有 proxy score，且要求 head_dim = index_dim = 128。
if [ "$CAP" = "120" ] || [ "$CAP" = "121" ]; then
  if has flashinfer.msa_ops; then
    MSA_IMPLS="torch msa-flashinfer"
    has freetoken.kernel.triton.minimax_m3_sparse && MSA_IMPLS="$MSA_IMPLS msa-freetoken"
    python benchmark.py --device cuda --suite causal --methods dense minimax-msa --impls $MSA_IMPLS \
        --head-dim 128 --index-dim 128 --dense-backend $DENSE --lengths $LENGTHS \
        --out "results/${TAG}_wsl_msa128.csv"
  fi
fi

python plot_results.py results/${TAG}_wsl_*.csv --out "figures/${TAG}_wsl"
