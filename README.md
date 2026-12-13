# Sparse Attention Lab · 稀疏注意力 GPU Kernel 对比实验

> 在**同一份合成 Q/K/V 输入**上，对五种经典稀疏注意力机制接入真实 GPU 融合 kernel，统一测量单层延迟、显存、逻辑 KV 读量与 tile 密度，序列长度覆盖到 **32K**，并在两张不同架构的 GPU 上对照。

`Python` · `PyTorch` · `Triton` · `FlexAttention` · `CUDA` · 支持 GQA

---

## 目录

1. [项目背景：为什么需要稀疏注意力](#一项目背景为什么需要稀疏注意力)
2. [项目概览：五种稀疏注意力](#二项目概览五种稀疏注意力)
3. [项目结构](#三项目结构)
4. [整体架构与运行流程](#四整体架构与运行流程)
5. [五种方法详解](#五五种方法详解)
6. [两个关键工程洞察](#六两个关键工程洞察)
7. [计算复杂度对比](#七计算复杂度对比)
8. [环境准备](#八环境准备)
9. [快速开始](#九快速开始)
10. [CSV 输出字段说明](#十csv-输出字段说明)
11. [测试](#十一测试)
12. [相关文档与局限](#十二相关文档与局限)

---

## 一、项目背景：为什么需要稀疏注意力

标准自注意力的计算为

$$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^{T}}{\sqrt{d_k}\vphantom{d}}\right)V$$

其中两次矩阵乘法（MatMul）的计算与显存开销都随序列长度呈 **$O(N^2)$** 增长。当序列从几千拉长到几万甚至几十万时，注意力层成为整个 Transformer 最主要的瓶颈。

![Attention 的 O(N²) MatMul 瓶颈](docs/images/bottleneck.png)

但大量实证研究表明，**真实模型中的注意力天然是稀疏的**：少数几个 key 位置就贡献了绝大部分注意力权重。下图左侧（H2O, NIPS 2023）显示各模型中注意力的稀疏程度，右侧（Minference, NIPS 2024）显示仅保留 Top-4096 个 key 就能达到 96.4% 的注意力召回率。

![真实模型中的注意力稀疏性证据](docs/images/attention-sparse.png)

既然只需要计算一小部分连接，就可以通过**稀疏注意力**把 $O(N^2)$ 的开销降到接近线性——本项目正是要系统对比这些稀疏机制在 GPU 上的真实实现与性能。

---

## 二、项目概览：五种稀疏注意力

实验对应汇报 PPT 中的五种方法，按连接模式是否依赖输入数据分为两类：

| 类别 | 方法 | 年份 | 核心思想 |
|---|---|---|---|
| **Fixed**（固定模式） | Sparse Transformer | 2019 | 局部注意力 + 跨步 / 块末端连接 |
| | BigBird | 2020 | 局部 + 随机 + 全局注意力，块级计算 |
| | ACC-ViT | 2024 | 在多个空洞率（dilation）下做窗口注意力 |
| **Input-Dependent**（输入依赖） | Native Sparse Attention (NSA) | 2025 | KV 压缩 + GQA 感知选块 + 滑窗注意力 |
| | MiniMax Sparse Attention (MSA) | 2026 | 轻量 indexer + block max 池化选出 top-k KV 块 |

![五种稀疏注意力方法分类](docs/images/outline.png)

实验包含两部分，对应两项核心要求：

1. **Core hardware implementation**：每种方法至少接入一个真正在 GPU 上执行的融合 kernel，并在计时之外与 PyTorch 参考实现做数值对照。
2. **Benchmark**：相同输入下比较单层延迟、峰值显存、逻辑 KV 读量与 tile 密度，序列长度到 32K，两台 GPU 对照。

---

## 三、项目结构

```
sparse_attention_lab/
├── benchmark.py          # 统一 runner：合成输入、装配 Case、CUDA Event 计时、输出 CSV
├── operators.py          # PyTorch gather + einsum 参考实现（五种方法的语义基准）
├── flex_backends.py      # FlexAttention 融合 kernel 适配层（Dense / Sparse Transformer /
│                         #   BigBird / ACC-ViT，含分解版与窗口重排版）
├── native_backends.py    # NSA Triton、MSA FlashInfer / FreeToken 适配层与选块校验
├── public_bigbird.py     # 直接调用 HuggingFace 原版 BigBird 算子
├── plot_results.py       # CSV → 延迟 / 加速比 / KV 读量三类图，并导出手动绘图用的数据表
├── test_operators.py     # 参考实现语义测试（CPU 可跑）
├── test_backends.py      # 各后端语义与选块契约测试（CPU 可跑）
├── scripts/
│   ├── run_windows.ps1   # Windows 原生环境完整实验脚本
│   └── run_wsl.sh        # WSL2 完整实验脚本（NSA / FlashInfer / FA2）
├── upstream/             # 八个公开仓库的只读固定提交快照（含 sources.json 与 SHA-256）
├── results/              # benchmark 输出 CSV；raw/ 下是逐次采样与运行元信息
├── figures/              # plot_results.py 的输出：图，以及 data/ 下的绘图数据表
└── docs/images/          # 本文档使用的配图
```

| 模块 | 职责 |
|---|---|
| `operators.py` | 纯 PyTorch 实现五种方法的参考前向，是所有 GPU kernel 对标的"正确答案" |
| `flex_backends.py` | 基于 FlexAttention（编译进 Triton 的 FlashAttention kernel）的融合后端 |
| `native_backends.py` | 第三方 GPU 算子懒加载适配，未安装的依赖会自动跳过而非报错 |
| `benchmark.py` | 统一入口，负责数据生成、Case 装配、计时、数值对照与 CSV 落盘 |

---

## 四、整体架构与运行流程

项目采用清晰的三层结构：

```
benchmark.py（装配 + 计时 + 落盘）
   ├── operators.py       → 参考实现（语义基准）
   ├── flex_backends.py   → FlexAttention / Triton 融合 kernel
   └── native_backends.py → NSA / FlashInfer / FreeToken 外部 kernel
```

一次完整 benchmark 的数据流：

1. **合成输入**：在 CPU 上用固定随机种子生成 Q `[L, H, D]`、K/V `[L, G, D]`，再搬到目标设备。固定种子保证不同设备、不同后端拿到**完全相同**的输入。
2. **装配 Case**：`make_cases()` 按方法逐个生成可调用的 `Case`，每个 Case 携带算子、逻辑 KV 工作量、tile 密度与数值对照字段。Block mask 等准备工作都在**计时之外**完成；需要重排数据的后端（`flex_factorized` 的跨步重排、`window_sdpa` 的窗口 gather）把重排算在**计时之内**。
3. **正确性校验**：先检查输出形状与有限性，再在计时之外与参考实现比对，记录最大绝对误差与是否通过容差。
4. **计时**：CUDA 上用 `cuda.Event` 测量纯 GPU 时间（默认 5 次预热 + 30 次采样，取 median / p95），同时记录增量峰值显存。
5. **落盘**：结果逐行写入 CSV，数值对照失败的行会保留但不中止整轮实验，末尾统一汇总。每次计时的原始采样写入 `results/raw/<名字>_samples.csv`，运行环境与全部参数写入 `results/raw/<名字>_meta.json`。

---

## 五、五种方法详解

### 1. Sparse Transformer（2019）

把全连接注意力拆成两个因子化的头，每个头只负责一部分连接，有两种模式：

- **Strided（跨步）**：一个头关注局部窗口（Near），另一个头按固定步长关注远处的 token（Strided）。
- **Fixed（固定）**：一个头关注同段内的近邻（Near），另一个头关注各段末尾的汇总 token（Ending）。

![Sparse Transformer 的两种因子化连接模式](docs/images/sparse-transformer-pattern.png)

两种模式都能在保持跨层长程信息流的同时，把单个注意力头的连接数从 $O(N^2)$ 降到 $O(N\sqrt N)$。

- 参考实现：`operators.py: sparse_transformer_plan()`
- 融合 kernel：`flex_backends.py: sparse_transformer_flex()`（直接 mask）、`SparseTransformerFactorized`（两路分解 + LSE 合并）

### 2. BigBird（2020）

由三种块级注意力组合而成：

- **Random（随机）**：每个 query 块随机连接少量 KV 块，保证图的连通性；
- **Window（窗口）**：滑动窗口捕获局部上下文；
- **Global（全局）**：首尾块作为全局 token，可访问全部 KV。

![BigBird 的随机 / 窗口 / 全局注意力及组合](docs/images/bigbird-pattern.png)

BigBird 从设计上就是**块对齐**的（块大小 64，适配 GPU/TPU 的矩阵单元），因此可以直接映射成块表，用批量稠密矩阵乘法实现，同时具备图论意义上的 Turing 完备性与长序列泛化能力。

- 参考实现：`operators.py: bigbird_plan()`；原版对照：`public_bigbird.py`
- 融合 kernel：`flex_backends.py: bigbird_flex()`（带 KV 组维度的 BlockMask）

### 3. ACC-ViT（2024）

面向视觉任务，把空洞卷积（Atrous / Dilated Convolution）的思想引入自注意力：在**多个空洞率**（dilation = 1, 2, 4）下分别做窗口注意力，每个元素只与相对距离为 $k, 2k, 3k, \dots$ 的元素相连，各分支结果再通过输入依赖的门控加权融合。

![ACC-ViT：空洞自注意力与空洞卷积的对应](docs/images/accvit-vs-conv.png)

- 参考实现：`operators.py: acc_vit_plan()`、`acc_vit()`
- 融合 kernel：`flex_backends.py: AccVitFlex`（mask_mod + score_mod）、`AccVitWindowSDPA`（窗口重排后批量 SDPA）

### 4. Native Sparse Attention / NSA（2025）

通过三个并行分支处理历史 KV，再用门控加权融合：

- **压缩分支（Compression）**：用 MLP 把局部 KV 窗口压缩成粗粒度 token，捕获长程宏观模式；
- **选择分支（Selection）**：依据压缩分支给出的分数，在每个 GQA 组内选出 top-n 个重要的 64-token 块；
- **滑窗分支（Sliding）**：保留最近的局部上下文（论文窗口大小 512）。

![NSA 三分支架构与各分支注意力掩码](docs/images/nsa-overview.png)

关键设计是**组内共享选块**：同一个 GQA 组内的所有 query 头复用同一组 KV 块索引，一次加载的 K/V 可被多个头复用。

- 参考实现：`operators.py: nsa()`
- 融合 kernel：`native_backends.py: make_triton_nsa()`（上游 Triton 三段 kernel，滑窗用 FA2，缺失时退回 Flex）

### 5. MiniMax Sparse Attention / MSA（2026）

分两步完成：

- **Step 1 · 索引分支（Index Branch）**：每个 GQA 组只用一个轻量 index query 头，对全部历史 index key 打分，经过 **Block Max Pool（块最大池化）** 得到每个 KV 块的分数，再 top-k 选块；
- **Step 2 · 稀疏分支（Sparse Branch）**：在选中的 KV 块上执行主注意力，同组所有 query 头共享块索引。

![MiniMax MSA 整体架构：索引分支 + 稀疏分支](docs/images/minimax-architecture.png)

Block Max Pool 取块内所有 logit 的最大值作为该块分数，对长上下文检索特别有利——只要块内存在一个强相关 token，该块就会被选中。

![Block Max Pool：块内取最大 logit](docs/images/block-max-pool.png)

- 参考实现：`operators.py: msa()`、`msa_block_ids()`
- 融合 kernel：`native_backends.py: FreeTokenMSA`（Triton，SM80 起通用）、`FlashInferMSA`（CuTe DSL，仅 SM120/121）

---

## 六、两个关键工程洞察

### 洞察 1：稀疏模式必须与硬件 tile 对齐

**逻辑上的稀疏不等于 GPU 上真正跳过了计算。** GPU 融合 kernel 以 tile（如 128×128）为单位遍历，只要一个 tile 里存在一个可见元素，整块就会被加载计算。

- Sparse Transformer 的跨步列在每个 128×128 tile 中都至少有一个可见元素，直接写 mask 时 tile 密度与稠密因果相同（4K 时 **0.52**），kernel 仍遍历全部下三角 tile，不会更快。
- 改用**数据重排 + 因子化**后，跨步 token 被排列成连续的稠密小 attention，局部分支密度降到 **0.06**，两路合计 **0.07**。
- ACC-ViT 同理：栅格顺序下窗口 token 分散、几乎全是 partial tile；重排成块对角小窗口后，4K 时比参考实现快约 4 倍（CPU 上的测量，GPU 结果以实验 CSV 为准）。

同样的逻辑稀疏度，只换一种数据布局，tile 级工作量就能相差一个数量级。

### 洞察 2：LSE 合并让"分块计算再合并"精确成立

各分支在 KV 互不相交的子集上分别做 attention，再利用 log-sum-exp（LSE）精确合并，数学上等价于在并集上做一次完整 softmax：

$$O=\sum_i \exp(\mathrm{LSE}_i-\mathrm{LSE})\,O_i,\qquad \mathrm{LSE}=\mathrm{logsumexp}(\mathrm{LSE}_i)$$

因子化 Sparse Transformer、NSA 多分支都依赖这一机制（实现见 `flex_backends.py: merge_lse()`），它也是 FlashDecoding 分块并行的同一原理。

---

## 七、计算复杂度对比

以 GQA 为基准，MSA 把主注意力的 $O(H\cdot d\cdot n)$ 替换为轻量索引分支 $O(h\cdot d\cdot n)$ 加上稀疏分支 $O(H\cdot d\cdot kB)$，其中索引头数 $h\ll H$、选中 token 数 $kB\ll n$。

![经典 GQA 与 MSA 的复杂度对比](docs/images/complexity.png)

---

## 八、环境准备

两台机器都先安装 CUDA 版 PyTorch（≥ 2.7；RTX 50 系列需要 CUDA 12.8 以上的 wheel）。FlexAttention 与所有 Triton kernel 依赖 Triton：Linux/WSL 的 PyTorch 自带 Triton；Windows 原生环境需安装与 PyTorch 版本匹配的社区版 [triton-windows](https://github.com/woct0rdho/triton-windows)。

```powershell
# Windows 原生
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -U "triton-windows<3.7"
python -c "import torch, triton; print(torch.__version__, triton.__version__, torch.cuda.get_device_capability())"
```

可选后端按需安装，未安装的会在脚本中自动跳过：

- **MSA FreeToken**：克隆 [FlashML-org/FreeToken](https://github.com/FlashML-org/FreeToken)，将其 `python/` 目录加入 `PYTHONPATH`。
- **NSA Triton**：`pip install git+https://github.com/XunhaoLai/native-sparse-attention-triton.git`（建议 WSL2）。
- **FlashAttention-2**：Linux/WSL 下 `pip install flash-attn --no-build-isolation`；Windows 可用社区预编译 wheel。
- **FlashInfer MSA（仅 SM120，WSL2）**：安装包含 `flashinfer.msa_ops` 的版本，且要求 head_dim = index_dim = 128。

---

## 九、快速开始

### 1. 先跑测试（CPU 即可）

```powershell
python -m unittest -v test_operators test_backends
```

### 2. 运行完整实验（推荐脚本）

```powershell
# RTX 5070 Ti，Windows 原生：comparison / causal / vision 三组，最长 32K，并自动出图
powershell -ExecutionPolicy Bypass -File scripts\run_windows.ps1 -Tag 5070ti `
    -FreeToken D:\src\FreeToken -NSASource D:\src\native-sparse-attention-triton

# WSL2：NSA Triton、FreeToken、FlashInfer（仅 SM120）与 FA2
bash scripts/run_wsl.sh 5070ti
# 显存或内存不足时调小长度（Windows 脚本对应 -MaxLength / -TorchMaxLength）
MAX_LENGTH=16384 TORCH_MAX_LENGTH=8192 bash scripts/run_wsl.sh 4060
```

### 3. 单独运行 benchmark

```powershell
python benchmark.py --device cuda --suite causal `
    --methods dense minimax-msa --impls torch msa-freetoken `
    --lengths 8192 32768 --out results/msa.csv
```

`--suite` 含义：

| Suite | 内容 | 长度要求 |
|---|---|---|
| `comparison` | 所有方法统一加因果约束（BigBird、ACC-ViT 为 adapter） | — |
| `causal` | 语言因果组：Dense、Sparse Transformer、NSA、MSA，可到 32K | — |
| `vision` | 二维双向组：Dense、BigBird、ACC-ViT | 长度为平方数，边长能被 窗口×dilation 整除（1024 / 4096 / 16384） |
| `native` | 依次运行 causal + vision | — |

### 4. 绘图

```powershell
python plot_results.py results/5070ti_causal.csv results/4060_causal.csv --out figures/
```

每组输出三张图：延迟曲线（log 坐标）、相对稠密基线的加速比、逻辑 KV 读量。数值对照未通过（`check_passed=False`）的行默认不画，`--include-failed` 可保留。

### 5. 实验数据保存在哪里（手动绘图用）

每次实验的数据分三层保存，都是纯文本，可以用 Excel、Origin 或 pandas 直接打开：

| 位置 | 内容 | 用途 |
|---|---|---|
| `results/<名字>.csv` | 每个 (方法, 实现, 长度) 一行：`median_ms`、`p95_ms`、`mean_ms`、`std_ms`、`min_ms`、`max_ms`、显存、逻辑 KV、tile 密度、数值对照 | 汇总表，带误差棒的图可直接用 mean / std |
| `results/raw/<名字>_samples.csv` | 每次计时一行（默认每个 Case 30 行），列为 `suite, method, variant, implementation, timing_scope, length, sample, ms` | 箱线图、换统计量、剔除离群点 |
| `results/raw/<名字>_meta.json` | 命令行、全部参数、PyTorch / CUDA / Triton 版本、GPU 型号与架构、时间 | 复现与图注 |
| `figures/<tag>/data/latency_*.csv`、`speedup_*.csv`、`kv_*.csv` | 宽表：第一列 `length`，之后每条曲线一列，与同名的图一一对应 | 复制进 Excel / Origin 直接出图 |
| `figures/<tag>/data/all_rows_long.csv` | 长表：全部行，另加 `series`（图例名）、`group`、`is_reference`、`plotted`、`dense_baseline_ms`、`speedup_vs_dense` | pandas / seaborn 自行筛选作图 |

只想重新导出数据表、不出图时加 `--no-figures`（此时不需要 matplotlib）：

```powershell
python plot_results.py results/5070ti_comparison.csv results/5070ti_causal.csv results/5070ti_vision.csv --out figures/5070ti --no-figures
```

`figures/legacy_5070ti/data/` 是用同一工具从改造前的旧结果（`results/rtx5070ti_*.csv`，仅 PyTorch 参考实现、1K/4K、wall-clock）导出的数据表，仅供对照，不代表硬件 kernel 的性能。

---

## 十、CSV 输出字段说明

| 字段 | 含义 |
|---|---|
| `implementation` | 实现名，与 `KERNELS.md` 第 9 节对照表对应 |
| `timing_scope` | `preprojected_layer_attention`：完整单层（含 NSA 压缩、MSA 打分与 top-k）；`attention_with_precomputed_indices`：固定索引后的 MSA 主 attention |
| `index_source` | 仅原生 MSA：固定索引行共享块表的来源后端 |
| `median_ms` / `p95_ms` | 延迟中位数与 95 分位（默认 5 次预热、30 次采样） |
| `mean_ms` / `std_ms` / `min_ms` / `max_ms` | 同一批采样的均值、样本标准差、最小值与最大值；逐次采样见 `results/raw/` |
| `timer` | CUDA 为 `cuda_event`（GPU 时间），CPU/MPS 为 `wall_clock` |
| `peak_cuda_extra_mib` | 计时阶段相对起点的峰值增量显存 |
| `mean_attention_kv_per_query_head` | 逻辑可见 KV 数（含多分支重复读取），与实现无关 |
| `mean_index_scores_per_query_group` | MSA indexer 的逻辑打分数，仍为 $O(N^2)$ |
| `block_density` | 遍历的 tile 面积之和 / $L^2$；稠密因果约 0.5，多分支相加可能超过 1。tile 超出序列末尾的部分不计，所以比一个 tile 还短的分支（如 4K 下 `flex_factorized` 的跨步分支）按实际长度计；kernel 内部的 tile 填充开销不在这一列里，以延迟为准 |
| `local_density` | 仅 `flex_factorized`：局部分支单独的 tile 密度 |
| `max_abs_vs_reference` | 与参考实现的最大绝对误差 |
| `check_passed` | 是否在容差内（bf16/fp16 默认 rtol=atol=3e-2，fp32 为 2e-3） |
| `check_scope` | `same_mask`：固定图样逐元素对照；`same_indices`：MSA 与 NSA 让参考实现消费原生 kernel 的同一份块表后对照。两者都判定，且对照调用的就是该行计时的那条路径（MSA 完整单层行直接消费 top-k 的原始块表，固定索引行消费共享的升序块表） |
| `selection_agreement` | 原生 MSA / NSA 选块与参考选块完全一致的（组, query）比例，单独记录，不计入 `check_passed` |

---

## 十一、测试

- `test_operators.py`：覆盖五种参考实现的语义，包括固定掩码 gather、BigBird 全局拓扑、分相窗口覆盖、MSA block max 与当前块保留、未来值屏蔽等。
- `test_backends.py`：在 CPU 上编译运行 FlexAttention 各后端并与参考实现对照（误差 1e-6 量级），并用 mock 假后端验证选块排序、合法性校验与共享块表契约。
- GPU 专用后端（NSA Triton、FreeToken、FlashInfer）由 benchmark 在计时之外与参考实现对照。

---

## 十二、相关文档与局限

**延伸文档**

- [KERNELS.md](KERNELS.md)：逐方法讲解 GPU kernel 实现细节（分块、按块跳过、在线 softmax、TMA、warp specialization），并定位到 `upstream/` 具体代码行。
- [IMPLEMENTATION_AUDIT.md](IMPLEMENTATION_AUDIT.md)：静态审查发现的问题与整改状态。
- `upstream/sources.json`：八个上游仓库的固定提交与每个文件的 SHA-256，保证可复现。

**说明与局限**

- 所有输入均为**合成单层张量**、权重随机，只衡量算子性能与数值正确性，不代表端到端模型质量；训练与完整模型实验需另行开展。
- 短序列（1K–4K）下 top-16 预算覆盖大部分 KV 块，稀疏方法通常反而比稠密慢，**性能交叉点预计在 16K–32K 才出现**（待两台 GPU 的实验结果确认）。
- NSA 打分矩阵在 32K 时以 fp32 物化约 512 MB，是其长序列显存瓶颈。
- MiniMax 官方 SM100（B200）kernel 无法在消费级显卡运行，仅收录源码于 `upstream/msa/` 供讲解。
