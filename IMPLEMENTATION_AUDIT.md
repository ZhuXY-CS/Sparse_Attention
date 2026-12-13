# 稀疏注意力实验代码静态审查

## 2026-12-13 第二轮复核后的修复

状态：`test_operators` 与 `test_backends` 共 34 项在 CPU（PyTorch 2.14）上全部通过。GPU 专用后端仍未在真机上运行，下面三项都只在 CPU 上用模拟后端和脚本桩验证过。

- **MSA 完整流程行核对的是计时路径本身。** 原先 `verify()` 先把选块结果排成升序再送入 `attend()`，而完整流程计时走的是 `attend(select())`，主算子直接消费 top-k 的原始块表（FreeToken 按分数排列，不是升序）。那时完整流程行的 `check_passed=True` 只能证明排序后的块表可用。现在 `verify()` 对同一份原始块表调用 `attend()`，再与参考实现在同一组块上的输出对照。固定索引行的计时路径是 `attend(共享升序块表)`，每个后端（包括提供块表的那个）都单独在共享块表上对照，不再沿用完整流程行的结论。回归测试用一个「排序后正确、原始块表会漏读块」的模拟后端确认：旧路径判通过，新路径判不通过。
- **`run_wsl.sh` 只把本次生成的 CSV 交给绘图。** 原先用 `results/${TAG}_wsl_*.csv` 通配，同一标签重跑且这次跳过 FlashInfer 时，上一次的 `*_wsl_msa128.csv` 会被画进新图。现在脚本逐个登记本次成功生成的文件；同一标签下不是本次生成的 CSV、采样文件和图不会被删除，脚本结束时逐个列出。
- **旧 CSV 的图例。** `(fixed idx)` 标记现在只在 `timing_scope` 明确等于 `attention_with_precomputed_indices` 时添加，缺列或空值一律按完整单层处理。用目录里实际保存的两张旧主表（`rtx5070ti_comparison.csv`、`rtx5070ti_native.csv`）核对过，30 行、9 条曲线都不带该标记。

## 2026-12-13 复核后的修复

状态：`test_operators` 与 `test_backends` 共 32 项（本节修复完成时的数目）在 CPU（PyTorch 2.14）上全部通过，`benchmark.py` 的 comparison / causal / vision 三组用 `torch` + `flex` 在 CPU 上端到端跑通。**GPU 专用后端（NSA Triton、FreeToken、FlashInfer）仍未在真机上运行**，它们的适配层只对照过 `upstream/` 快照里的函数签名与张量格式；`results/` 里也还没有新流程的 GPU 结果。

- **NSA 硬件行有了判定。** 原先只记录端到端误差、不判定。现在 `operators.nsa()` 可以接受外部块表并返回自己的块表（格式同上游 `topk_idx`），benchmark 把上游 kernel 选出的块表交给参考实现后对照完整单层输出，`check_scope = same_indices`，按容差判定，选块一致率另记在 `selection_agreement`。这项对照本身尚未在 GPU 上验证过，首跑若出现 `CHECK FAILED`，先看 `max_abs_vs_reference` 是略超容差还是量级不对。
- **选块打分改为 fp32 累加。** 参考实现原先用 bf16 做索引打分，舍入会把分数接近的块排反；CPU 模拟显示一个完全正确的 kernel 在 8K 时 `selection_agreement` 也只有约 0.92。现在 MSA 的索引打分与 NSA 压缩分支的分数都按 fp32 累加，与原生 kernel（bf16 输入、fp32 累加器）一致。
- **计时口径统一。** `flex_factorized` 的 Q/K/V 跨步重排与段尾抽取原先在构造时完成（计时外），而 `window_sdpa` 的窗口 gather 在计时内。现在两者的重排都计入延迟，block mask 的构造都不计入。
- **`block_density` 不再虚高。** tile 超出序列末尾的部分不计。原先比一个 tile 还短的分支按完整 128² 计，默认参数下 `flex_factorized` 在 256 时显示 32.75、1024 时 2.23；现在分别是 0.76 与 0.24。4K 时 strided 两路合计由 0.19 变为 0.07（局部分支 0.06 不变），fixed 仍为 0.11。README 与 KERNELS.md 的数字已同步。
- **`run_wsl.sh` 不再静默退出。** `MAX_LENGTH` 小于 32768 时原先在第 8 行因 `set -e` 直接退出。已改写长度过滤，并新增 `TORCH_MAX_LENGTH`。
- **绘图。** 图例移到坐标区外，20 色 × 7 种标记避免曲线同色，横轴标实际长度；改造前的旧 CSV 不再被误标成 `(fixed idx)`；非 benchmark 汇总格式的 CSV 会被跳过而不是报错。
- **实验数据落盘。** 汇总 CSV 新增 `mean_ms`、`std_ms`、`min_ms`、`max_ms`；每次计时的原始采样写入 `results/raw/<名字>_samples.csv`，运行环境与参数写入 `results/raw/<名字>_meta.json`；`plot_results.py` 在 `<out>/data/` 下导出与每张图对应的宽表和一份全量长表，`--no-figures` 只导出数据。
- 更正：下一节所写「共 17 项」在当时实际是 23 项。

## 2026-12-13 更新

- 五种方法都接入了 GPU 融合 kernel：Sparse Transformer、BigBird、ACC-ViT 走 FlexAttention（另有分解版和窗口重排版），NSA 走上游 Triton，MSA 走 FreeToken Triton 与 FlashInfer SM120。说明见 [KERNELS.md](KERNELS.md)。
- 计时改为 CUDA Event，默认 5 次预热、30 次采样。每个硬件 kernel 在计时外与参考实现对照，误差写入 `max_abs_vs_reference`。
- 新增 `test_backends.py`。在 CPU（PyTorch 2.14）上，`test_operators` 与 `test_backends` 共 17 项全部通过，Flex 各后端与参考实现的最大误差在 1e-6 量级。GPU 专用后端（NSA Triton、FreeToken、FlashInfer）尚未在真机上运行。
- 正式实验前的四项复核已处理：绘图按 head_dim / index_dim 分组并接受 FA2 基线，重复数据点报错；超过 `--check-max-length` 时 MSA 不再跑参考计算，Sparse Transformer 不再构造逐 token 索引表（新增回归测试）；Windows 脚本按实际 import 探测 NSA Triton 与 FreeToken，修正 PowerShell 5.1 下的探测语法与编码，并检查每步退出码；README / KERNELS 写明 `block_density`、`local_density`、`check_passed` 与容差的口径。
- MSA 固定索引行改为所有后端消费同一份块表（新增 `index_source` 列与回归测试）；数值对照不通过的行在 benchmark 末尾汇总、默认不进图；Sparse Transformer 的逻辑 KV 统计改在 CPU 上用 int64 计算，避开 MPS 的 FP64 限制。
- 下文表格中「ACC-ViT 相对位置项和输入依赖门控未实现」「NSA 短序列分支问题」两项已在上一版修复，并有对应测试；表格保留为整改前的记录。

## 上一版整改状态

- NSA 修复了短前缀的提前返回。无完整压缩窗时压缩贡献为零，选择和滑窗继续运行。新增 31、32、33、63、64、65 token 回归用例。
- ACC-ViT 增加各 dilation 的相对位置偏置和输入依赖门控。用预投影 Q 作为门控输入，并用随机参数做单层算子实验。
- 主 runner 增加可选 NSA Triton/FA2 与 FlashInfer SM120 MSA 路径。MSA 先复用同一份选块索引核对输出，再区分完整流程与固定索引计时。
- 本轮只检查源码语法、调用接口与打包。未运行单元测试和 benchmark。下文保留整改前的审查记录。

审查对象为 PPT 第 5 页的五种方法，以及项目的 `operators.py`、`benchmark.py`、`public_bigbird.py`、`test_operators.py` 和固定提交的上游源码。本轮只做源码、文件和调用链核对。现有结果 CSV 属于此前实验。

## 交付状态

**五种机制的单层 PyTorch 前向和统一 benchmark 入口齐全。原版或融合硬件内核的统一对比尚未完成。** 主 benchmark 通过 PyTorch gather 和 einsum 执行稀疏分支。固定连接预先构建，数据相关的 NSA 压缩与选块、MSA 索引打分和 Top-K 在计时内。输出包含单层延迟、吞吐、增量峰值显存和逻辑 KV 数。可汇报为同输入的机制预实验。

| PPT 方法 | 当前代码实现 | 尚需完成的部分 |
|---|---|---|
| Sparse Transformer | `sparse_transformer_plan()` 包括 local + strided 的并集，以及同段 + 历史段尾的 fixed 变体。 | 论文和 OpenAI 示例可以分开执行 local / strided，fixed 的上游也支持按 head 选择不同末端块。当前实验使用明确的单层并集和共享段尾配置。旧版 OpenAI TensorFlow/CUDA 内核已收集，主 runner 尚无对应后端。 [OpenAI 源码](https://github.com/openai/sparse_attention/blob/master/attention.py) |
| BigBird | 本地 block-sparse 实现含 local、固定随机块、首尾 global 块。另有 `public_bigbird.py` 直接调用已安装的 Transformers 双向算子。 | 这是已有独立原库入口的稀疏方法。上游实现另构造完整 attention probabilities，计时包含这部分开销。主 runner 的 GQA 随机块策略与原库的 MHA 不是逐头同一配置。 [Transformers 源码](https://github.com/huggingface/transformers/blob/main/src/transformers/models/big_bird/modeling_big_bird.py) |
| ACC-ViT | 二维多 dilation window partition、各分支 attention、随机预生成 gate 加权融合。 | 原论文的相对位置项和输入依赖的门控计算未实现。现有代码是多尺度窗口 attention 的算子复现。未核验到作者独立发布的 ACC-ViT 源码。DilateFormer 可对照 dilation 的实现，但它使用滑动邻域，不能直接替换这里的分相窗口。 [ACC-ViT §3.1–3.3](https://arxiv.org/abs/2403.04200) · [DilateFormer 源码](https://github.com/JIAOJIAYUASD/dilateformer) |
| Native Sparse Attention | 实现了压缩、组内共享选块、原始 KV attention、滑窗和三路融合。包括压缩窗口至选块的重叠权重及首块、前一块、当前块保留。 | 存在下文的短序列分支问题。当前压缩是简化的合成投影。公开 Triton 实现与 cuDNN NSA 可对应到压缩、Top-K、选择和滑窗，尚未接进当前统一入口。 [Triton 实现](https://github.com/XunhaoLai/native-sparse-attention-triton) · [cuDNN NSA](https://docs.nvidia.com/cudnn/operations/sparse_attention/nsa) |
| MiniMax MSA v1 | 按论文做 GQA 独立 block max、保留当前块、Top-K 与因果 sparse attention。 | 主 runner 是 PyTorch 参考路径，MiniMax 原仓库的 SM100 内核仅作为源码和接口参考。FlashInfer 有独立的 SM120 实现，可用于 5070 Ti 的下一轮硬件对照。 [论文 v1](https://arxiv.org/html/2606.13392v1) · [MiniMax 源码](https://github.com/MiniMax-AI/MSA) · [FlashInfer MSA](https://docs.flashinfer.ai/api/sparse.html#flashinfer-msa-ops) |

## 代码完整性问题

### NSA 短前缀的选择支路

`operators.py` 的 `nsa()` 在全序列长度小于 32 时直接返回滑窗输出。将一段 31-token 序列原样扩充到 32 token 后，原先 31 个 query 的压缩分支仍没有可见压缩窗口，但选择分支会读首个原始 KV 块中的可见部分并参与融合。输入前缀相同，首批 query 的分支图却随整段长度改变。该问题来自全序列长度的提前返回，默认 1K/4K 跨不过这个边界。

建议缺少压缩窗口时令压缩贡献为零，保留合法的原始 KV 选择和滑窗。验收使用固定 Q/K/V 与 gate，检查 31/32/33 及 63/64/65 token 的相同前缀输出，再同步更新 `benchmark.py` 的 NSA 逻辑 KV 统计。

### 测试能覆盖的范围

- 已有检查涵盖固定掩码上的 gather 与稠密 SDPA 数值对照、BigBird 的 global 拓扑、分相窗口覆盖、MSA block max 与保留本块、以及部分因果未来值屏蔽。
- MSA 的现有两个组在小测试里恰好选中同一个远块。还需有两个组必须选中不同远块的用例，并分别校验选块和给定相同索引的主 attention 输出。
- ACC-ViT 应对照所有二维 phase 的窗口边界、不同 dilation 的单支结果和门控和为 1 的融合输出。补齐相对位置项和输入门控后，它们也应有各自的小例子。
- BigBird 应补一个已知 seed 的 local/random/global 块集合核对，再固定同一个随机表做本地算子与公开算子的数值验证。Dense probabilities 是独立的诊断开销。

## 新收集的公开源码与入口

源码记录见 [audit_sources.json](upstream/audit_sources.json)。完整仓库提供编译依赖，本地快照供阅读和代码审查。

- **5070 Ti 的 MSA 硬件路线。** FlashInfer `msa_proxy_score → msa_topk_select → msa_sparse_attention` 分别覆盖 block-max 打分、选择和主算子。重点看 `upstream/flashinfer_msa/flashinfer/msa_ops/` 的 API、`cute_dsl/sparse_prefill_sm12x.py` 和 `tests/msa_ops/test_msa_ops.py`。SM120 主算子取 `head_dim=128`、`block_size=128`。文档中的 proxy score 也用 128 维输入，和主实验默认的 `head_dim=64`、`index_dim=32` 不同。迁移时先固定同一组已选索引验证主算子，再接完整 indexer。按论文 v1 保留每个 GQA 组自己的分数与块索引，`reduce_heads` 设为 `False`。 [Proxy score API](https://docs.flashinfer.ai/generated/flashinfer.msa_ops.msa_proxy_score.html) · [Sparse attention API](https://docs.flashinfer.ai/generated/flashinfer.msa_ops.msa_sparse_attention.html)
- **MSA 的独立对照。** FreeToken 的 `minimax_m3_sparse.py` 提供 Triton 打分、Top-K、主 attention 和自己的数值测试，可核查缓存 layout 和 prefill 调用顺序。其模型实现带可配置的首块/局部块保留规则，做逐项对照时须按论文 v1 固定相同的保留预算。 [FreeToken M3 调用链](https://github.com/FlashML-org/FreeToken/blob/main/python/freetoken/attention/m3_sparse.py)
- **视觉稀疏实现对照。** DilateFormer 的 `models/dilateformer.py` 可辅助阅读多 dilation 的 PyTorch 写法。本地保留只读参考。仓库固定提交未发现许可证，便携包保留出处与提交。ACC-ViT 的完整性以原论文为准。 [DilateFormer](https://github.com/JIAOJIAYUASD/dilateformer)

## 汇报口径

建议写为「完成五种稀疏模式的单层前向与统一 benchmark，硬件后端按方法核验中」。`--suite native` 指保持语言因果与视觉双向语义，不能用来判断是否调用上游原生内核。1K 时 MSA 默认预算覆盖全部 128-token 块，NSA 的 64-token 选块预算也覆盖全部 16 块。用更长序列和逻辑 KV 数验证选块确实生效，再比较延迟。硬件对比优先做 NSA 或 MSA，一张图中同时标明 attention-only 与含索引/压缩的单层范围。
