# PPT 稀疏注意力对比实验

按 PPT 第 5 页，主实验方法为 Sparse Transformer、BigBird、ACC-ViT、Native Sparse Attention（NSA）、MiniMax Sparse Attention v1（MSA）。Dense SDPA 作为稠密基线。

实验分两部分，对应导师的两项要求：

1. **Core hardware implementation。** 每种方法至少接入一个真正在 GPU 上执行的融合 kernel，并在计时外与 PyTorch 参考实现做数值对照。各 kernel 在 GPU 上怎么实现（分块、按块跳过、在线 softmax、TMA、warp specialization 等）见 [KERNELS.md](KERNELS.md)。
2. **Benchmark。** 同一组合成 Q/K/V 下，比较单层延迟、显存、逻辑 KV 读量和 tile 密度，序列长度到 32K，两台 GPU 对照。

[Notion 学习笔记](https://app.notion.com/434db337f53581608044cc9279539a2f) 按 PPT 顺序展示五种机制的静态图、手算与核心代码。[静态审查](IMPLEMENTATION_AUDIT.md) 记录早期审查发现及整改状态。

## 文件

| 文件 | 内容 |
|---|---|
| `operators.py` | PyTorch gather + einsum 参考实现，五种方法的语义基准 |
| `flex_backends.py` | FlexAttention 融合 kernel：Dense、Sparse Transformer（直接 mask 与分解两种）、BigBird、ACC-ViT（Flex 与窗口重排 SDPA 两种） |
| `native_backends.py` | NSA Triton、MSA FlashInfer（SM120）、MSA FreeToken（Triton）适配层与选块校验 |
| `benchmark.py` | 统一 runner，CUDA Event 计时，输出 CSV |
| `public_bigbird.py` | 直接调用 HF Transformers 原版 BigBird 算子 |
| `plot_results.py` | CSV → 延迟、加速比、KV 读量三类图 |
| `test_operators.py`、`test_backends.py` | 参考实现与各后端的语义测试，CPU 可跑 |
| `scripts/run_windows.ps1`、`scripts/run_wsl.sh` | 两台设备的完整实验脚本 |
| `upstream/` | 公开源码快照，只读，用于 KERNELS.md 的行号定位。`sources.json`、`audit_sources.json` 记录提交与 SHA-256 |
| `results/rtx5070ti_*.csv` | 改造前的历史结果（旧格式、wall-clock 计时），仅供参考，汇报请用新结果 |

## 各方法的硬件 kernel

| 方法 | `--impls` | 实现 | RTX 5070 Ti（SM120） | RTX 4060（SM89） |
|---|---|---|---|---|
| Dense | 始终运行；`flex` 额外加一行 | SDPA（FA2/cuDNN 自动选择）；`--dense-backend flash2` 用官方 FA2 | ✓ | ✓ |
| Sparse Transformer | `flex` | `flex_attention`：逐 token mask；`flex_factorized`：局部 + 转置后的跨步两路稠密，LSE 合并 | ✓ | ✓ |
| BigBird | `flex` | 带 KV 组维度的 BlockMask | ✓ | ✓ |
| ACC-ViT | `flex` | `flex_attention`：mask_mod + score_mod；`window_sdpa`：窗口重排后批量 SDPA | ✓ | ✓ |
| NSA | `nsa-triton` | 上游 Triton 压缩、选块、稀疏 attention；滑窗用 FA2，未安装时用 Flex | ✓ | ✓ |
| MSA v1 | `msa-freetoken` | FreeToken Triton：block-max 打分、bitonic top-k、GQA 稀疏 attention | ✓ | ✓ |
| MSA v1 | `msa-flashinfer` | FlashInfer CuTe DSL，union-tile 调度；要求 head_dim = index_dim = 128 | ✓（Linux/WSL） | ✗ |

MiniMax 官方 kernel 只支持 SM100（B200），两台设备都不能运行，源码收录在 `upstream/msa/` 供 KERNELS.md 讲解。

## 环境准备

两台机器都先装 CUDA 版 PyTorch（≥ 2.7；RTX 50 系列需要 CUDA 12.8 以上的 wheel）。FlexAttention 和所有 Triton kernel 依赖 Triton。Linux/WSL 的 PyTorch 自带 Triton；Windows 原生环境需要社区维护的 [triton-windows](https://github.com/woct0rdho/triton-windows)，版本要与 PyTorch 匹配（见其 README 的对照表）。

```powershell
# Windows 原生（两台通用）
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -U "triton-windows<3.7"   # 以 torch 2.10 对应 3.6 为例，其他版本先查对照表
python -c "import torch, triton; print(torch.__version__, triton.__version__, torch.cuda.get_device_capability())"
```

可选后端按需安装，没装的会在脚本里被跳过：

- **MSA FreeToken。** 克隆 [FlashML-org/FreeToken](https://github.com/FlashML-org/FreeToken)，检出 `audit_sources.json` 记录的提交，把它的 `python/` 目录加入 `PYTHONPATH`（`run_windows.ps1 -FreeToken <路径>` 会自动处理）。只用到 Triton kernel，不需要安装整个推理引擎。
- **NSA Triton。** `pip install git+https://github.com/XunhaoLai/native-sparse-attention-triton.git@<sources.json 中的提交>`。建议在 WSL2 下安装。
- **FlashAttention-2。** Linux/WSL 下 `pip install flash-attn --no-build-isolation`；Windows 可用社区预编译 wheel（例如针对 sm_120 的 [flash-attention-windows-wheels](https://github.com/PLISGOOD/flash-attention-windows-wheels/releases)）。只影响 Dense 的 `flash2` 行和 NSA 的滑窗分支。
- **FlashInfer MSA（仅 5070 Ti，WSL2）。** 按 [FlashInfer 文档](https://docs.flashinfer.ai/api/sparse.html) 安装包含 `flashinfer.msa_ops` 的版本。

4060 那台机器系统内存只有 8 GB。Triton 和 Inductor 首次编译时内存占用较高，建议关闭其他程序；WSL2 默认只分到一半内存，所以这台机器优先用 Windows 原生环境。

## 运行

```powershell
# 先确认测试通过（CPU 也可以跑）
python -m unittest -v test_operators test_backends

# 5070 Ti，Windows 原生：comparison / causal / vision 三组，最长 32K，并出图
powershell -ExecutionPolicy Bypass -File scripts\run_windows.ps1 -Tag 5070ti -FreeToken D:\src\FreeToken -NSASource D:\src\native-sparse-attention-triton

# 4060，Windows 原生；显存或内存不足时把 -MaxLength 调到 16384、-TorchMaxLength 调到 8192
powershell -ExecutionPolicy Bypass -File scripts\run_windows.ps1 -Tag 4060 -FreeToken D:\src\FreeToken -NSASource D:\src\native-sparse-attention-triton
```

脚本开头会实际 import FreeToken 与 NSA Triton，导入失败的后端会被跳过并列出。**NSA 的硬件行只有在 NSA Triton 导入成功时才会出现**，否则 causal 组里只有 NSA 的 PyTorch 参考行，脚本结束时会提醒改用 WSL 脚本补齐。两台设备都要有 NSA 硬件结果，才能做双卡对比。

```bash
# WSL2：NSA Triton、FreeToken、FlashInfer（仅 SM120）与 FA2
bash scripts/run_wsl.sh 5070ti
bash scripts/run_wsl.sh 4060        # 4060 上 FlashInfer 自动跳过
```

单独运行时用 `--impls` 选择实现，`--methods` 选择方法，例如：

```powershell
python benchmark.py --device cuda --suite causal --methods dense minimax-msa --impls torch msa-freetoken --lengths 8192 32768 --out results/msa.csv
python public_bigbird.py --device cuda --length 4096 --out results/bigbird_upstream.csv   # 需要 transformers
```

`--suite` 的含义：`comparison` 让所有方法都加因果约束（BigBird、ACC-ViT 为 adapter）；`causal` 为语言组（Dense、Sparse Transformer、NSA、MSA），可以测到 32K；`vision` 为二维双向组（Dense、BigBird、ACC-ViT），长度必须是平方数且边长能被 `窗口 × 每个 dilation` 整除，可选 1024、4096、16384；`native` 等于 causal 加 vision。PyTorch 参考实现在 `--torch-max-length`（默认 16384）以上不计时，数值对照在 `--check-max-length`（默认 8192）以上跳过。

### Nsight Compute

分析单个 kernel 的带宽和算力利用率（用于 roofline 图）：

```powershell
ncu --set full -k regex:"triton|flex|sparse" -c 5 -o results/ncu_msa python benchmark.py --device cuda --suite causal --methods minimax-msa --impls msa-freetoken --lengths 16384 --warmup 1 --repeat 1 --out results/tmp.csv
```

## CSV 列

| 列 | 含义 |
|---|---|
| `implementation` | 实现名，对照表见 KERNELS.md 第 9 节 |
| `timing_scope` | `preprojected_layer_attention` 为完整单层（含 NSA 压缩、MSA 打分与 top-k）；`attention_with_precomputed_indices` 为固定索引后的 MSA 主 attention，同组内所有 MSA 后端消费同一份块表 |
| `index_source` | 仅原生 MSA。完整单层行为本后端自己；固定索引行为共享块表的来源，FreeToken 可用时取 FreeToken，否则取 FlashInfer |
| `timer` | CUDA 上为 `cuda_event`（GPU 时间），CPU/MPS 为 `wall_clock` |
| `median_ms`、`p95_ms` | 默认 5 次预热、30 次采样 |
| `peak_cuda_extra_mib` | 计时阶段相对起点的峰值增量显存 |
| `mean_attention_kv_per_query_head` | 逻辑可见 KV 数，含多分支重复读取，和实现无关 |
| `mean_index_scores_per_query_group` | MSA indexer 的逻辑打分数，仍为 O(L²) |
| `block_density` | 该行所有 attention 调用实际遍历的 tile 面积之和 / L²，边界 tile 按完整 `BLOCK²` 计。单次调用时就是非空 tile 比例（稠密因果约 0.5）；多分支方法（`flex_factorized`、ACC-ViT 各 dilation）把各分支相加，可能超过 1。短序列下分支序列不足一个 tile 时会被高估 |
| `local_density` | 仅 `flex_factorized`：局部分支单独的 tile 密度。KERNELS.md 第 3 节「0.52 → 0.06」指的是这一列，两路合计看 `block_density` |
| `max_abs_vs_reference` | 与参考实现的最大绝对误差，只在 `--check-max-length` 以内计算；`check_scope` 为 `same_mask`、`same_indices` 或 `end_to_end` |
| `check_passed` | 按 `torch.allclose` 判定是否在容差内：bf16/fp16 默认 rtol = atol = 3e-2，fp32 为 2e-3，可用 `--check-rtol/--check-atol` 覆盖。`same_mask`（Flex 各后端）与 `same_indices`（MSA 主算子）判定；`end_to_end`（NSA）只记误差、留空不判定。不通过时终端打印 `CHECK FAILED` |
| `selection_agreement` | 原生 MSA 选块与参考选块完全一致的 (组, query) 比例。单独记录，不计入 `check_passed`：bf16 下并列分数可能选到不同块，这不影响同索引主算子的正确性 |

## 汇报建议

每台设备画三张图：`median_ms` 随长度变化、相对 Dense 基线的加速比、每个 query head 的逻辑 KV 数（`plot_results.py` 自动生成）。绘图按 (suite, 设备, dtype, heads, kv_heads, head_dim, index_dim) 分组，WSL 的 64 维与 128 维结果分到不同的图；加速比的基线是同组 `implementation = dense_baseline` 的行，SDPA 或 FA2 都可以，两者都在时用 FA2。同组出现重复的 (曲线, 长度) 会直接报错，不会静默覆盖。需要注意的现象：

- 1K–4K 时 NSA 与 MSA 的 Top-16 预算覆盖了大部分 KV 块，选块基本不起作用，稀疏方法通常比稠密慢；长度到 16K–32K 才能看到交叉点。
- Sparse Transformer 直接写成逐 token mask 时 `block_density` 与稠密因果相同，没有加速；`flex_factorized` 才体现出稀疏的收益。汇报 tile 密度时注明口径：4K 时 strided 的局部分支 0.06、两路合计 0.19，fixed 为 0.03 与 0.11，逐 token mask 为 0.52。ACC-ViT 同理，对比 `flex_attention` 与 `window_sdpa`。这两组对比说明稀疏模式需要和硬件 tile 对齐。
- MSA 的 FlashInfer 与 FreeToken 同表。固定索引那两行用的是同一份块表（`index_source` 相同），KV 访问集合一致，差别只来自 union-tile 调度与逐 token 调度。完整单层那两行各自选块，选块差异会同时影响延迟，两者不要混读。
- 数值对照不通过（`check_passed = False`）的行保留在 CSV 里，benchmark 结束时汇总列出，`plot_results.py` 默认不画并逐条打印；确需画出时加 `--include-failed`。
- 4060 与 5070 Ti 的对比说明 kernel 对架构的依赖：FlashInfer MSA 只能在 SM120 上运行，MiniMax 官方 kernel 只能在 SM100 上运行。
- 所有输入都是合成的单层张量，权重随机，不涉及模型质量。端到端模型和训练需要另外实验。
#   S p a r s e _ A t t e n t i o n  
 