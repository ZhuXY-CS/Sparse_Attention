# 稀疏注意力在 GPU 上的 kernel 实现

本文对应导师要求的 core hardware implementation 中「讲清楚 kernel 怎么实现」的部分。每节先说明这种方法在硬件上要解决的问题，再给出公开源码中的关键位置（路径相对 `upstream/`，行号对应 `sources.json` / `audit_sources.json` 记录的固定提交），最后说明本项目 benchmark 里对应哪一行。

## 0. 总览

| 方法 | 公开硬件实现 | 本项目入口（`--impls`） | 5070 Ti（SM120） | 4060（SM89） |
|---|---|---|---|---|
| Dense 基线 | FlashAttention-2；PyTorch SDPA | `dense/sdpa`、`flex`、`--dense-backend flash2` | 可用 | 可用 |
| Sparse Transformer | OpenAI blocksparse（TF1 + 旧 CUDA，已无法在新卡编译） | `flex`：`flex_attention` 与 `flex_factorized` | 可用 | 可用 |
| BigBird | HF Transformers（gather + bmm） | `flex`；原版对照 `public_bigbird.py` | 可用 | 可用 |
| ACC-ViT | 作者未开源；窗口划分参考 TorchVision MaxViT | `flex`：`flex_attention` 与 `window_sdpa` | 可用 | 可用 |
| NSA | XunhaoLai/native-sparse-attention-triton | `nsa-triton` | 可用（Linux/WSL 更稳） | 可用 |
| MiniMax MSA v1 | MiniMax 官方（仅 SM100）；FlashInfer `msa_ops`（SM120）；FreeToken Triton（SM80+） | `msa-flashinfer`、`msa-freetoken` | 两者均可 | 只有 FreeToken |

## 1. 共同底座：FlashAttention 的分块与在线 softmax

所有现代稀疏 kernel 都是在 FlashAttention 的循环结构上改「遍历哪些 KV 块」。理解了这一节，后面每种方法只需要看它怎么改这一个循环。

**分块。** 一个 CTA（thread block）负责一个大小为 `kBlockM` 的 query 块，把 Q 块留在 shared memory / 寄存器里，然后沿 KV 方向一块一块（`kBlockN`）读入 K、V，每块做一次 `S = Q Kᵀ`（tensor core MMA）、softmax 更新、`O += P V`。完整的 `L×L` 分数矩阵从不写回 HBM，HBM 流量从 O(L²) 降到 O(L·d)。

**按块跳过。** 因果和滑窗约束在进入循环之前就换算成块范围：`flash/csrc/flash_attn/src/flash_fwd_kernel.h:92-101` 计算 `n_block_min` / `n_block_max`，因果时 `n_block_max` 截到对角线所在块，滑窗时 `n_block_min` 截到窗口左端。循环被拆成两段：`:276-385` 是靠近对角线、需要逐元素 `apply_mask` 的块（`:337`），`:387-416` 是完全可见、不调用 mask 的块。这个「空块不进循环、满块不算 mask、只有边界块逐元素 mask」的三分法，就是后面 FlexAttention BlockMask 的 full / partial 块划分。

**在线 softmax。** `flash/csrc/flash_attn/src/softmax.h:137-168` 的 `softmax_rescale_o` 对每个新块：先求新的行最大值 `m_new = max(m_old, rowmax(S))`，把旧的累加器和行和都乘 `exp2((m_old − m_new)·scale·log2e)`，再对当前块算 `P = exp2(S·scale·log2e − m_new)` 并累加。用 `exp2` 代替 `exp` 是因为 GPU 的 SFU 原生支持 `ex2.approx`，`log2e` 预先乘进 scale。最终 `O / rowsum` 并输出 `LSE = m + log(rowsum)`。

**LSE 的用途。** LSE 让「在不相交的 KV 子集上分别做 attention，再合并」成为精确运算：`O = Σᵢ exp(LSEᵢ − LSE) · Oᵢ`，其中 `LSE = logsumexp(LSEᵢ)`。FlashDecoding 的 split-K、NSA 的多分支、本项目的 `SparseTransformerFactorized` 都依赖这一点（`flex_backends.py: merge_lse`）。

**流水线。** FA2 用 `cp.async`（SM80 引入）把下一块 K/V 从 HBM 异步拷到 shared memory，同时计算当前块（`flash_fwd_kernel.h:343-349` 在 softmax 之前就发出下一块 K 的拷贝）。SM90/SM100 上这一步换成 TMA 和专门的 load warp，见第 7 节。

## 2. 块稀疏的三种执行模型

把稀疏注意力映射到 tensor core 时，公开实现大致分三类，本项目 benchmark 里三类都有：

| 模型 | 代表 | 做法 | 代价 |
|---|---|---|---|
| 非融合三步 | OpenAI blocksparse | SDD matmul 只算非零块的 `QKᵀ` → 块稀疏 masked softmax → DSD matmul | 块稀疏的分数矩阵要写回 HBM 再读出 |
| gather 后稠密 | HF BigBird；本项目 `pytorch_port` | 把每个 query 块要看的 KV 块 gather 成连续张量，再做稠密 bmm | KV 被复制多份，显存和带宽随复制倍数增加 |
| 融合 + 块表 | FlexAttention、NSA Triton、FlashInfer/FreeToken MSA | FlashAttention 循环里按块表（或 top-k 索引）只加载被选中的 KV 块 | 稀疏粒度必须和 tile 对齐，否则跳不掉 |

第三类是当前主流。FlexAttention 的块表叫 BlockMask：对每个 query 块存 `kv_num_blocks` 与 `kv_indices`（部分可见块）以及 `full_kv_num_blocks` 与 `full_kv_indices`（全可见块），kernel 循环只遍历这两张表，前者调用用户的 `mask_mod`，后者跳过。benchmark 的 `block_density` 列是该行所有 attention 调用实际遍历的 tile 面积之和除以 L²：单次调用时就是非空 tile 占全部 tile 的比例，多分支时各分支相加。它决定了融合 kernel 的计算量上界。

## 3. Sparse Transformer（PPT 6–8 页）

**原版 kernel。** OpenAI blocksparse 接受一个 `[heads, Lq/块, Lk/块]` 的块级布局（`openai_blocksparse/blocksparse/transformer.py:61-127`），先转成 CSR，再生成三张查找表：`nt_lut` 给 `QKᵀ`（SDD），`nn_lut`/`tn_lut` 给 `PV` 及反向（`xn_lut`，`:161-180`）。softmax kernel `bst_masked_softmax`（`openai_blocksparse/src/bst_softmax_op_gpu.cu:13-140`）每个 CTA 处理一行 query，把该行的 LUT 预取进 shared memory（`:45-70`），块内再用 64 位位掩码表达逐元素可见性，用 PTX `prmt` 指令把被屏蔽位置换成 `-inf`（`:100-110`），行最大值和行和用 warp shuffle 归约（`:120-140`）。这是 2019 年的非融合方案，分数矩阵按块写回 HBM。

**关键发现：逐 token 的 stride 无法按 tile 跳过。** 论文的 strided 模式是「局部 128 + 每隔 128 取一列」，fixed 模式是「同段 + 每段末尾 16 个 token」。这两种列在每个 128 宽的 KV tile 里都至少有一个可见元素，所以直接写成 `mask_mod` 时，BlockMask 的密度和稠密因果完全相同（本项目在 CPU 上测得 4K 时 `block_density` 为 0.52，8K 时 0.51，与稠密因果相同）。kernel 照样遍历全部下三角 tile，只是多了逐元素 mask 的开销，不会比稠密快。

**解决办法：分解成两路稠密子问题。** 论文的 factorized attention 思路，以及 OpenAI 公开示例 [attention.py](https://github.com/openai/sparse_attention/blob/master/attention.py) 中的 `strided_transpose`（本地快照未收录该文件）的做法是把长度为 L 的序列看作 `[L/stride, stride]` 的矩阵再转置，这样同一同余类的 token 变成连续的一段，strided 注意力就变成「对每一列做一次长度 L/stride 的稠密因果 attention」。本项目 `flex_backends.py: SparseTransformerFactorized` 实现了这一点：

- strided：局部分支 `0 ≤ q−k < 128` 是带状的，只覆盖对角线附近约 2 个 tile；跨步分支 reshape 成 `[128 批, L/128 长度]`，用严格因果（`k < q`，避免和局部分支重复计入 `k = q`）批量执行。
- fixed：同段分支是块对角的；段尾 token 先紧凑拼成 `(L/128)·16` 个 KV，只按段号做因果。
- 两路的 KV 集合不相交，用第 1 节的 LSE 公式合并，和参考实现逐元素一致（CPU 上误差约 1e-6）。4K 时 strided 的局部分支 tile 密度从 0.52 降到 0.06（CSV 的 `local_density`），加上跨步分支合计 0.07（`block_density`）；fixed 为 0.03 与 0.11。8K 时 strided 合计降到 0.04。
- 口径说明：跨步分支每个批次只有 L/128 个 token（4K 时 32 个），不足一个 128×128 的 tile，密度按实际的 (L/128)² 计；kernel 内部仍按固定大小的 tile 执行，这部分填充开销不反映在密度里，要看延迟。把 Q/K/V 重排成跨步布局、抽出段尾 KV 的开销计入 `flex_factorized` 的延迟，block mask 的构造不计入。

汇报时可以把这一页作为「稀疏模式必须和硬件 tile 对齐」的例子：同样的逻辑稀疏度，换一种数据布局，tile 级工作量能差一个数量级。

## 4. BigBird（PPT 9–12 页）

**原版实现。** HF Transformers 的 `bigbird_block_sparse_attention`（`bigbird/src/transformers/models/big_bird/modeling_big_bird.py:295-630`）完全用 PyTorch 张量运算写成，没有自定义 kernel，结构和论文图 1 一一对应：第一个和最后一个 query 块是 global，直接对全部 KV 做稠密 matmul（`:409` 起）；第二块和倒数第二块单独拼 KV（`:418-440`）；中间块把相邻三个 KV 块按块位移拼起来做带状乘积（`:474-487`），随机块用 `torch_gather_b2`（`:704`）按随机表 gather 后再乘（`:491`），四类分数在最后一维拼接后一起 softmax（`:508-515`）。`:629` 起为了返回 `attention_probs` 还会构造一个稠密的 `L×L` 概率矩阵，这是 `public_bigbird.py` 测得原版偏慢的主要原因。

**硬件映射。** BigBird 的设计本来就是块对齐的（论文用块大小 64，以适配 TPU/GPU 的矩阵单元），所以它可以直接写成 BlockMask。本项目 `bigbird_flex` 先从参考实现的 gather 表还原出 `[G, 块行, 块列]` 的布尔块表，再写一个查表 `mask_mod`。随机块按 KV 组各不相同，所以 BlockMask 要带 head 维（`H=heads`，`h // 每组头数` 查组号）。块大小 64 而 Flex 默认 tile 128 时，每个 128 tile 里会混着可见和不可见的 64 子块，变成 partial tile；可以用 `--flex-block 64` 对比 tile 粒度的影响。

## 5. ACC-ViT（PPT 13–14 页）

ACC-ViT 作者没有公开代码。它的「空洞窗口注意力」在硬件上和 Swin / MaxViT 的窗口注意力属于同一类：MaxViT 的 grid attention 就是 dilation = 边长 / 窗口的特例。TorchVision 的实现（`torchvision/torchvision/models/maxvit.py`）先用 `WindowPartition`（`:227-252`）把特征图 reshape / permute 成 `[窗口数, 窗口内 token, C]`，再做普通的批量稠密 attention，最后 `WindowDepartition`（`:253-282`）还原；相对位置偏置是一张 `(2w−1)²` 的表，按 `_get_relative_position_index`（`:43`）查表后加到分数上（`:141-180`）。

**关键发现：栅格顺序下窗口 token 不连续。** 4×4、dilation 为 4 的窗口里，16 个 token 分散在 16 行、间隔 4 列。直接写成 `mask_mod` 时，几乎每个 128×128 tile 都只有零星几个可见元素，全部是 partial tile，逐元素 mask 和 `score_mod` 查表的开销反而比 gather 参考实现还大（CPU 上 1K 时 Flex 35 ms，参考 13 ms）。

**解决办法：先重排再批量稠密。** `flex_backends.py: AccVitWindowSDPA` 按 TorchVision 的思路，用 `partition_windows` 给出的 token 编号把每个窗口的 Q/K/V gather 成连续的 `[窗口数, H, 16, D]`，注意力就成了块对角矩阵，每个窗口是一次 16×16 的小 SDPA。相对位置偏置（和栅格因果约束）只依赖窗口内槽位，所有窗口共用一个 `[H, 16, 16]` 的 `attn_mask`。CPU 上 4K 时比参考实现快 4 倍。GPU 上这是一次 gather、一次批量 SDPA、一次 scatter，代价是 Q/K/V 各复制一次，比参考实现按 query 复制 KV 小得多。

## 6. NSA（PPT 15–26 页）

使用 XunhaoLai/native-sparse-attention-triton 的三段 Triton kernel，本项目 `native_backends.make_triton_nsa` 按论文顺序串起来。

**压缩分支。** `linear_compress` 把每 32 个 token（步长 16）拼接后乘一个 `[32·d, d]` 的矩阵，得到约 L/16 个压缩 KV。`nsa/native_sparse_attention/ops/triton/compressed_attention.py:28` 的 `forward_kernel` 是一个标准的 FlashAttention 前向，只是 KV 换成了压缩序列，因果条件换成「压缩窗口的结束位置 ≤ query 位置」，并输出 LSE。

**选块。** 论文要求用压缩分支的注意力概率给 64-token 块打分。为了不在前向 kernel 里物化概率，上游的做法是用前向保存的 LSE 再算一遍分数：`score_kernel`（`:852` 起）对每个 GQA 组把组内各头的概率 `exp(S − LSE)` 求和，`_transform_score_kernel`（`:1030` 起）按压缩窗口与 64 块的重叠关系把分数映射到块上，同时把首块和最近 2 块的分数设成最大（对应论文的 init / local 保留）；最后在 PyTorch 里 `score.topk(...).indices.sort()`（`:1290`）。这里有两个值得汇报的工程细节：第一，打分矩阵 `[KV 组, L, L/16]` 是 fp32 物化的，32K 时约 512 MB，这是 NSA 在长序列上的显存瓶颈；第二，长度超过 32768 时上游退回逐组计算（`:1258-1259`），以规避一个已知 bug。

**稀疏分支。** `ops/triton/topk_sparse_attention.py:27-173` 的 `forward_kernel` 按 `(batch, KV 组, query)` 划分 grid。一个 program 负责一个 token 的一个 GQA 组，把组内所有 query 头叠成 MMA 的 M 维（`BLOCK_SIZE_H`，`:65-68`），然后遍历该组选中的 top-k 个 KV 块（`:128`），每块做 `tl.dot(q, k)`（`:140`）和在线 softmax（`:142-158`，同样用 `exp2`）。这就是 NSA 论文强调的「组共享选块」在硬件上的意义：同组的头共享同一组 KV 块，所以一次加载的 K/V 能被多个头复用，tensor core 的 M 维由头数而不是 query 数构成。代价是 M 维小：本项目默认每组 4 个头，Triton 的 `tl.dot` 要求 M ≥ 16，所以 75% 的 MMA 是填充。论文的配置是每组 16 个头，正好填满；汇报时可以用 `--heads 32 --kv-heads 2` 演示组大小对稀疏分支效率的影响。

**滑窗分支。** 用 FlashAttention-2 的 `window_size`，即第 1 节 `n_block_min` 的块级跳过。没有安装 `flash_attn` 时，本项目退回 FlexAttention 的滑窗 BlockMask，行为相同。

## 7. MiniMax MSA v1（PPT 27–31 页）

MSA 的前向分三步：轻量 indexer 算每个 query 对每个 128-token 块的最大 logit（block max）、按组 top-k 选块、在选中块上做稀疏 attention。三份公开实现针对三种硬件，正好可以讲清楚 GPU 架构差异。

### 7.1 MiniMax 官方：SM100（B200）

**indexer 复用稠密 FMHA。** block max 本质上是「不做 softmax 和 PV 的 attention」：分数 tile 算出来后只取每行最大值。MiniMax 没有单独写 indexer kernel，而是给 SM100 的稠密 FMHA 主循环加了一个模式开关 `SparseAttnMode::OnlyScore`（`msa/python/fmha_sm100/csrc/include/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp:160-175`）：这时 softmax warp 读出分数 tile 后只做行最大值（`:913-947`），不算 exp、不做 PV，直接把 tile max 写回 HBM。一个 128 宽的 KV tile 正好对应一个 MSA 块，所以 tile max 就是 block max。

**warp specialization。** 这个主循环是 Blackwell 数据中心卡的典型写法，一个 CTA 内的 warp 按角色分工，用硬件 barrier 组成的流水线通信（`:337-360`）：load warp 用 TMA 把 Q、K、V 从 HBM 搬进 shared memory（`PipelineQ`、`PipelineKV` 都是 `PipelineTmaUmmaAsync`）；MMA warp 发出 `tcgen05` UMMA 指令，结果写进 Tensor Memory（TMEM）而不是寄存器；两个 softmax warp 各负责一个 query 子块，从 TMEM 读分数做在线 softmax（`PipelineS`）；correction warpgroup 负责旧累加器的 rescale（`PipelineC`、`PipelineO`）；epilogue 写回结果。TMEM 的 512 列被划分成 S0/S1/O0/O1 四块（`:315-330`），两个 query 子块的 S 和 O ping-pong 使用，MMA warp 算一个子块时 softmax warp 处理另一个，tensor core 不停顿。

**top-k。** `msa/python/fmha_sm100/csrc/include/sparse_topk_select.cuh` 用多轮直方图找阈值：先按 fp16 高 11 位分 2048 个桶，用 `cub::BlockScan` 找到第 k 大所在的桶，必要时再用 fp32 的后续位细化（`:549-560`）；选出的块号最后由单个 warp 做 bitonic 排序（`:474`、`:711`）。比逐行全排序省得多。

**稀疏 attention。** CuTe-DSL 实现，入口见 `msa/python/fmha_sm100/sparse.py`。它先用 `build_k2q_csr` 把「每个 query 选了哪些块」（q2k）倒排成「每个 KV 块被哪些 query 选中」（k2q 的 CSR），按 KV 块调度：每个 KV 块只用 TMA 加载一次，再和所有选中它的 query 相乘。

### 7.2 FlashInfer：SM120（RTX 5070 Ti）

RTX 50 系列的 SM120 和 B200 的 SM100 名字都叫 Blackwell，但 SM120 没有 `tcgen05` 和 TMEM，矩阵乘仍然是 Ampere 以来的 warp 级 `mma.sync`。所以 MiniMax 的 SM100 kernel 在 5070 Ti 上根本无法运行，需要重新写。FlashInfer 的 `flashinfer_msa/flashinfer/msa_ops/cute_dsl/sparse_prefill_sm12x.py` 用 `warp.MmaF16BF16Op(..., (16, 8, 16))`（`:321`）做 MMA，用 `cpasync.CopyG2SOp`（`:306`，`:599-600`）做异步拷贝。

它的调度是「union tile」（类注释 `:28-30`）：一个 64-query 的 tile 先求出组内所有 token 选中块的并集，并为每个并集块记一个位掩码，标记 tile 里哪些 token 选了它（`mUnionBlocks`、`mUnionMasks`，`:249-251`）。主循环遍历并集块（`:523-526`），每块只加载一次，计算时用位掩码加因果条件屏蔽没选它的 token（`:626` 起），在线 softmax 同样用 `exp2`（`:650-682`）。相邻 query 选的块高度重叠时，这比每个 token 各读一遍省很多带宽。proxy score（indexer）也有 SM12x 专用实现 `proxy_score_sm12x.py`，`MsaProxyScoreSm12x`（`:103`）在 tile 内用 `fmax` 归约出 block max（`:492-496`）。

### 7.3 FreeToken：Triton（RTX 4060 也能跑）

`freetoken_msa/python/freetoken/kernel/triton/minimax_m3_sparse.py` 移植自 vLLM 的 MiniMax-M3 实现，三个 kernel 和 MSA 的三步一一对应：

- `_index_block_score_kernel`（`:109-190`）：64 个 query 一个 tile，按 128 一块遍历索引 K，`tl.dot` 后对块内取 `tl.max`，只写出 `[头, query, 块]` 的块分数。
- `_topk_index_kernel`（`:201-290`）：每个 query 一个 program，用 bitonic merge 在寄存器里做 top-k；当前块通过把分数设成 `1e29` 强制入选（`:243-247`），本项目按论文 v1 设 `init_blocks=0、local_blocks=1`。
- `_gqa_sparse_fwd_kernel`（`:579-713`）：和 NSA 的稀疏分支同构，一个 program 负责一个 token 的一个 KV 组，组内头叠成 M 维（`BLOCK_SIZE_H ≥ 16`），遍历 top-k 块做在线 softmax（`:643-693`）。

### 7.4 三种调度方式的对比

| 实现 | 调度单位 | 一个 KV 块被加载的次数 | 适用硬件 |
|---|---|---|---|
| FreeToken / NSA Triton | query 为中心：每个 token 的每个组一个 program | 每个选中它的 token 一次，复用只靠 L2 | 任何支持 Triton 的 GPU |
| FlashInfer SM120 | query tile 的并集 | 每个 64-query tile 一次 | SM120/121 |
| MiniMax SM100 | KV 为中心：k2q CSR | 每个 KV 块一次 | SM100 |

benchmark 中 `msa-flashinfer` 与 `msa-freetoken` 在 5070 Ti 上同表，`timing_scope = attention_with_precomputed_indices` 那两行消费同一份块表（由 FreeToken 选出，记在 `index_source`），只比较主 attention，可以直接看出 union tile 相对逐 token 调度节省了多少。如果各后端用自己的选块，union 的大小和相邻 query 的重叠程度都会变，调度差异就和选块差异混在一起了。

## 8. 三种 GPU 的硬件差异

| | RTX 4060 Laptop | RTX 5070 Ti Laptop | B200 |
|---|---|---|---|
| 计算能力 | SM89（Ada） | SM120（消费级 Blackwell） | SM100（数据中心 Blackwell） |
| tensor core 指令 | `mma.sync` | `mma.sync`（含 FP4/FP6 新格式） | `tcgen05.mma`，累加器在 TMEM |
| HBM→SMEM 拷贝 | `cp.async` | `cp.async`、TMA | TMA（可多播） |
| Tensor Memory | 无 | 无 | 每 SM 256 KB |
| 能跑的 MSA kernel | FreeToken | FreeToken、FlashInfer | 三者 |

这一页解释了为什么同一个算法在不同卡上需要不同的 kernel：MiniMax 的 kernel 把累加器放在 TMEM、用独立的 MMA warp 发射异步 MMA，这些在 SM120 和 SM89 上都不存在。稀疏 kernel 比稠密 kernel 更依赖架构，因为它的瓶颈通常是「按索引不规则地加载 KV 块」，而 TMA、异步拷贝和 shared memory 容量直接决定了这类加载能不能和计算重叠。

## 9. 与 benchmark 输出的对应关系

| CSV `implementation` | 对应 kernel | 本文章节 |
|---|---|---|
| `dense_baseline` / `flex_attention`（dense） | SDPA 自动选 FA2 / cuDNN；Flex 因果 | 1 |
| `flex_attention`（sparse-transformer） | 逐 token mask，tile 密度与稠密相同 | 3 |
| `flex_factorized` | 两路稠密 + LSE 合并 | 1、3 |
| `flex_attention`（bigbird） | 带 head 维的块表 | 4 |
| `flex_attention` / `window_sdpa`（acc-vit） | 逐元素 mask / 窗口重排后批量 SDPA | 5 |
| `upstream_triton+fa2`、`upstream_triton+flex` | NSA 三段 Triton | 6 |
| `flashinfer_sm12x` | union tile、`mma.sync` | 7.2 |
| `freetoken_triton` | 逐 token 的 Triton 三步 | 7.3 |
| `pytorch_port` 等 | gather 后稠密的参考实现 | 2 |

`max_abs_vs_reference` 是每个硬件 kernel 与参考实现的最大绝对误差，`check_passed` 是按容差（bf16/fp16 默认 3e-2）的判定结果。`same_mask` 表示固定图样下逐元素对照，判定；`same_indices` 表示 MSA 与 NSA 用同一份块索引对照，判定：MSA 的完整单层行对照的是计时路径本身，主算子直接消费本后端 top-k 的原始块表（FreeToken 按分数排列，不是升序），参考实现在同一组块上计算；固定索引行另外在共享的升序块表上对照；NSA 的选块由上游压缩分支算出，bf16 下分数接近的块可能和参考实现排序不同，所以把上游 kernel 选出的块表交给参考实现，再对照完整单层输出（压缩、选择、滑窗三路融合后）。原生选块是否与参考一致另记在 `selection_agreement`，不影响 `check_passed`。

## 建议的 PPT 页面

按这份文档可以整理出大约 6 页：第 1 页讲 FlashAttention 的分块、按块跳过和在线 softmax（第 1 节，配 `n_block_min/max` 和 `softmax_rescale_o` 的代码截图）；第 2 页讲块稀疏的三种执行模型（第 2 节表格）；第 3 页讲 tile 对齐，用 Sparse Transformer 的 tile 密度 0.52 → 0.06（局部分支，两路合计 0.07，标明口径）和 ACC-ViT 窗口重排两个例子（第 3、5 节）；第 4 页讲 NSA 的组共享选块与 GQA 组大小（第 6 节）；第 5 页讲 MSA 在 SM100 上的 warp specialization 和 TMEM（第 7.1 节）；第 6 页讲三种 GPU 的差异与三种 MSA 调度（第 7.4、8 节），再接 benchmark 结果。
