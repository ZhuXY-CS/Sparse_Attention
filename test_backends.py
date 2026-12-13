"""硬件后端的语义测试。FlexAttention 在 CPU 上也能编译运行，因此这些测试不需要 GPU。

GPU 专用的 FlashInfer / FreeToken / NSA Triton 由 benchmark 在计时外与参考实现对照，
这里只用一个纯 PyTorch 的假后端检查它们共用的选块校验和排序逻辑。
"""
import unittest

import torch

from flex_backends import (AccVitFlex, AccVitWindowSDPA, SparseTransformerFactorized, bigbird_flex,
                           dense_flex, sparse_transformer_flex)
from native_backends import NativeMSA, check_blocks, sort_padded
from operators import (acc_vit, acc_vit_plan, bigbird_plan, msa_attention_from_blocks,
                       msa_selected_blocks, run_fixed, sparse_transformer_plan)

TOL = dict(rtol=1e-4, atol=1e-4)


class FlexTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(7)
        n, h, g, d = 256, 4, 2, 32
        cls.q, cls.k, cls.v = torch.randn(n, h, d), torch.randn(n, g, d), torch.randn(n, g, d)

    def test_sparse_transformer_matches_gather(self):
        for mode in ("strided", "fixed"):
            plan = sparse_transformer_plan(256, "cpu", 32, 8, mode)
            ref = run_fixed(self.q, self.k, self.v, [plan], 64, "single")
            op, density = sparse_transformer_flex(self.q, self.k, self.v, 32, 8, mode, block_size=32)
            torch.testing.assert_close(op(), ref, **TOL)
            self.assertLess(density, 1.0)
            factorized = SparseTransformerFactorized(self.q, self.k, self.v, 32, 8, mode, block_size=32)
            torch.testing.assert_close(factorized(), ref, **TOL)
            # 两路合计的口径见 TimingScopeAndDensityTests，这里只比较局部分支。
            self.assertLess(factorized.local_density, density)

    def test_bigbird_matches_gather_per_kv_group(self):
        for causal in (True, False):
            plan = bigbird_plan(256, 2, "cpu", 16, 2, causal, 5)
            ref = run_fixed(self.q, self.k, self.v, plan, 64, "disjoint_rows")
            op, _ = bigbird_flex(self.q, self.k, self.v, plan, 2, 16, causal, block_size=32)
            torch.testing.assert_close(op(), ref, **TOL)

    def test_acc_vit_flex_and_window_sdpa_match_reference(self):
        bias = 0.1 * torch.randn(2, 4, 7, 7)
        weight, gate_bias = torch.randn(2 * 32, 32) / 6, torch.randn(2 * 32)
        for causal in (True, False):
            plan = acc_vit_plan(16, 4, [1, 2], "cpu", causal, bias)
            ref = acc_vit(self.q, self.k, self.v, plan, 64, weight, gate_bias)
            flex = AccVitFlex(self.q, self.k, self.v, 16, 4, [1, 2], causal, bias, weight, gate_bias, 32)
            window = AccVitWindowSDPA(self.q, self.k, self.v, 16, 4, [1, 2], causal, bias, weight, gate_bias)
            torch.testing.assert_close(flex(), ref, **TOL)
            torch.testing.assert_close(window(), ref, **TOL)

    def test_dense_flex_matches_sdpa(self):
        op, density = dense_flex(self.q, self.k, self.v, True, 32)
        qh = self.q.transpose(0, 1)
        kh, vh = [x.repeat_interleave(2, 1).transpose(0, 1) for x in (self.k, self.v)]
        ref = torch.nn.functional.scaled_dot_product_attention(qh, kh, vh, is_causal=True).transpose(0, 1)
        torch.testing.assert_close(op(), ref, **TOL)
        self.assertAlmostEqual(density, (8 * 9 / 2) / 64)


class BenchmarkAccountingTests(unittest.TestCase):
    def test_sparse_transformer_kv_formula_matches_plan(self):
        from benchmark import mean_kv, sparse_transformer_kv
        for n in (100, 256, 1000):
            for mode in ("strided", "fixed"):
                plan = sparse_transformer_plan(n, "cpu", 32, 8, mode)
                self.assertAlmostEqual(sparse_transformer_kv(n, 32, 8, mode), mean_kv([plan], n), places=6)

    def test_acc_vit_kv_formula_matches_plan(self):
        from benchmark import mean_kv
        for causal in (True, False):
            plan = acc_vit_plan(16, 4, [1, 2], "cpu", causal)
            self.assertAlmostEqual(mean_kv(plan, 256), 2 * ((16 + 1) / 2 if causal else 16), places=6)

    def test_factorized_density_counts_both_branches(self):
        # 4K、默认 span 128 / tile 128：两路合计也应明显低于逐 token mask（实测 0.07、0.11 对 0.52）。
        n = 4096
        q, k, v = torch.randn(n, 2, 16), torch.randn(n, 1, 16), torch.randn(n, 1, 16)
        for mode in ("strided", "fixed"):
            op = SparseTransformerFactorized(q, k, v, 128, 16, mode)
            _, direct = sparse_transformer_flex(q, k, v, 128, 16, mode)
            self.assertGreater(op.density, op.local_density)
            self.assertLess(op.density, direct / 2)


    def test_long_lengths_skip_reference_index_tables(self):
        """超过 --torch-max-length 与 --check-max-length 时不应构造逐 token 的参考索引表（32K 时为 GiB 级）。"""
        import sys
        from unittest import mock
        import benchmark

        argv = ["benchmark.py", "--device", "cpu", "--suite", "causal", "--impls", "torch",
                "--methods", "sparse-transformer", "nsa", "minimax-msa", "--lengths", "512",
                "--torch-max-length", "256", "--check-max-length", "256"]
        boom = mock.Mock(side_effect=AssertionError("reference plan built"))
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(benchmark, "sparse_transformer_plan", boom), \
                mock.patch.object(benchmark, "causal_plan", boom):
            args = benchmark.parse_args()
            cases = list(benchmark.make_cases(args, 512, torch.device("cpu"), torch.float32, "causal"))
        self.assertEqual(cases, [])
        boom.assert_not_called()


class FakeNativeMSA(NativeMSA):
    """模拟原生 kernel 的输出习惯：块号按分数降序、-1 在末尾。"""

    def select(self):
        blocks = msa_selected_blocks(self.index_q, self.index_k, self.chunk)
        return blocks.flip(-1).roll(1, dims=-1)  # 打乱顺序，-1 不一定在末尾

    def attend(self, blocks):
        return msa_attention_from_blocks(self.q, self.k, self.v, sort_padded(blocks, 99), self.chunk)


class RecentBlocksMSA(FakeNativeMSA):
    """另一个合法但不同的选块策略：总是取最近的 16 块。用来模拟两个后端选块不一致。"""

    def select(self):
        n, groups = len(self.q), self.k.shape[1]
        current = torch.arange(n) // 128
        blocks = current[:, None] - torch.arange(16)[None]
        return blocks.masked_fill(blocks < 0, -1)[None].expand(groups, -1, -1).to(torch.int32)

    def attend(self, blocks):
        self.seen = blocks.clone()
        return super().attend(blocks)


class SharedIndexTests(unittest.TestCase):
    def test_fixed_index_rows_consume_one_shared_block_table(self):
        import sys
        from unittest import mock
        import benchmark
        import native_backends as nb

        n = 2560  # 20 块，top-16 不能覆盖全部，两种选块策略会不同
        argv = ["benchmark.py", "--device", "cpu", "--suite", "causal", "--methods", "minimax-msa",
                "--impls", "msa-freetoken", "msa-flashinfer", "--head-dim", "128", "--index-dim", "128",
                "--heads", "2", "--kv-heads", "1", "--lengths", str(n)]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(nb, "FreeTokenMSA", FakeNativeMSA), \
                mock.patch.object(nb, "FlashInferMSA", RecentBlocksMSA):
            args = benchmark.parse_args()
            cases = list(benchmark.make_cases(args, n, torch.device("cpu"), torch.float32, "causal"))
        full = [c for c in cases if c.scope == "preprojected_layer_attention"]
        fixed = [c for c in cases if c.scope == "attention_with_precomputed_indices"]
        self.assertEqual([c.port for c in fixed], ["freetoken_triton", "flashinfer_sm12x"])
        self.assertEqual({c.index_source for c in fixed}, {"freetoken_triton"})
        # 完整单层行各用自己的选块，所以一致率不同；固定索引行都通过同索引对照。
        self.assertEqual(full[0].selection_agreement, 1.0)
        self.assertLess(full[1].selection_agreement, 1.0)
        self.assertTrue(all(c.check_passed for c in fixed))
        # FlashInfer 的固定索引行实际收到的是 FreeToken 的块表，而不是自己的最近 16 块。
        fixed[1].operation()
        flash_native = fixed[1].operation.func.__self__
        shared = sort_padded(FakeNativeMSA.select(flash_native), 20)
        torch.testing.assert_close(flash_native.seen, shared)
        self.assertFalse(torch.equal(flash_native.seen, sort_padded(flash_native.select(), 20)))


class PrefixReadingMSA(FakeNativeMSA):
    """模拟 FreeToken 的真实契约：top-k 按分数输出（非升序）、-1 在末尾；

    主算子只读每行前 min(topk, 可见块数) 个槽位，不排序、不跳过 -1。
    """

    def select(self):
        blocks = msa_selected_blocks(self.index_q, self.index_k, self.chunk)
        return blocks.sort(-1, descending=True).values          # 合法块在前（降序），-1 在末尾

    def attend(self, blocks):
        real_topk = (torch.arange(len(self.q)) // 128 + 1).clamp_max(blocks.shape[-1])
        read = torch.arange(blocks.shape[-1])[None, None] < real_topk[None, :, None]
        return msa_attention_from_blocks(self.q, self.k, self.v, blocks.masked_fill(~read, -1), self.chunk)


class PaddingFirstMSA(PrefixReadingMSA):
    """有缺陷的后端：top-k 把 -1 放在前面。排序后的块表没问题，原始块表会让主算子漏读块。"""

    def select(self):
        return FakeNativeMSA.select(self)


class FullFlowCheckTests(unittest.TestCase):
    """完整流程行的数值对照必须走计时路径 attend(select())，不能先把块表排序。"""

    def cases(self, backend):
        import sys
        from unittest import mock
        import benchmark
        import native_backends as nb

        n = 2560
        argv = ["benchmark.py", "--device", "cpu", "--suite", "causal", "--methods", "minimax-msa",
                "--impls", "msa-freetoken", "--heads", "2", "--kv-heads", "1", "--head-dim", "16",
                "--index-dim", "16", "--lengths", str(n)]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(nb, "FreeTokenMSA", backend):
            args = benchmark.parse_args()
            cases = list(benchmark.make_cases(args, n, torch.device("cpu"), torch.float32, "causal"))
        return {c.scope: c for c in cases}

    def test_unsorted_raw_table_is_checked_as_the_timed_path_uses_it(self):
        from unittest import mock
        seen = []
        original = PrefixReadingMSA.attend

        def spy(self, blocks):
            seen.append(blocks.clone())
            return original(self, blocks)

        with mock.patch.object(PrefixReadingMSA, "attend", spy):
            rows = self.cases(PrefixReadingMSA)
            full, fixed = rows["preprojected_layer_attention"], rows["attention_with_precomputed_indices"]
            self.assertTrue(full.check_passed)
            self.assertLess(full.max_abs, 1e-5)
            self.assertTrue(fixed.check_passed)
            # 对照时主算子收到的第一份块表就是 select() 的原始输出（降序），而不是排序后的版本。
            raw = full.operation.__self__.select()
            self.assertTrue(torch.equal(seen[0], raw))
            self.assertFalse(torch.equal(raw, sort_padded(raw, 20)))
            # 固定索引行另外在共享的升序块表上对照，与它的计时路径一致。
            self.assertTrue(torch.equal(seen[1], sort_padded(raw, 20)))
            # 计时用的 forward() 与对照走的是同一条路径、同一份输出。
            torch.testing.assert_close(full.operation(), original(full.operation.__self__, raw))

    def test_backend_that_mishandles_its_own_raw_table_fails_the_full_flow_row(self):
        rows = self.cases(PaddingFirstMSA)
        full, fixed = rows["preprojected_layer_attention"], rows["attention_with_precomputed_indices"]
        # 完整流程实际消费的原始块表会漏读块：这一行必须判不通过。
        self.assertIs(full.check_passed, False)
        self.assertGreater(full.max_abs, 1e-3)
        # 排序后的共享块表本身是好的，固定索引行通过。两行的结论互不沿用。
        self.assertTrue(fixed.check_passed)
        self.assertEqual(fixed.max_abs, 0.0)


class NativeMSAContractTests(unittest.TestCase):
    def test_verify_sorts_checks_and_reports_agreement(self):
        torch.manual_seed(3)
        n, h, g, d = 640, 4, 2, 16
        q, k, v = torch.randn(n, h, d), torch.randn(n, g, d), torch.randn(n, g, d)
        native = FakeNativeMSA(q, k, v, torch.randn(n, g, 16), torch.randn(n, 16), 64)
        blocks, error, passed, agreement = native.verify()
        self.assertEqual(error, 0.0)
        self.assertTrue(passed)
        self.assertEqual(agreement, 1.0)
        check_blocks(blocks, n, g)

    def test_verify_without_check_skips_reference_but_validates_blocks(self):
        torch.manual_seed(4)
        n, h, g, d = 384, 4, 2, 16
        native = FakeNativeMSA(torch.randn(n, h, d), torch.randn(n, g, d), torch.randn(n, g, d),
                               torch.randn(n, g, 16), torch.randn(n, 16), 64)
        blocks, error, passed, agreement = native.verify(check=False)
        self.assertEqual((error, passed, agreement), (None, None, None))
        check_blocks(blocks, n, g)

    def test_check_rejects_missing_current_block(self):
        blocks = msa_selected_blocks(torch.randn(300, 1, 8), torch.randn(300, 8), 64)
        blocks[0, 200, 0] = -1
        with self.assertRaises(RuntimeError):
            check_blocks(sort_padded(blocks, 3), 300, 1)


class FakeTritonNSA:
    """用参考实现模拟 NSA 原生 kernel：run() 返回 (输出, 上游格式的块表)。

    mode="own" 用参考实现自己的选块；"recent" 换一份合法但不同的块表（最近 16 块），
    模拟 bf16 下选块不一致；"broken" 在 "recent" 的基础上把输出算错。
    """
    sliding_name = "fake"

    def __init__(self, q, k, v, gates, weight_k, weight_v, window, topk, mode="own"):
        from functools import partial
        from operators import causal_plan, nsa
        n = len(q)
        pos = torch.arange(n)
        sliding = causal_plan(pos[:, None] - torch.arange(min(window, n)), pos, n)
        self.reference = partial(nsa, q, k, v, sliding, gates, weight_k, weight_v, 64, top_blocks=topk)
        self.mode = mode
        recent = (pos // 64)[:, None] - torch.arange(topk - 1, -1, -1)[None]
        self.recent = recent.masked_fill(recent < 0, 99).sort(-1).values
        self.recent = self.recent.masked_fill(self.recent == 99, -1)[None].expand(k.shape[1], -1, -1).to(torch.int32)

    def run(self):
        if self.mode == "own":
            return self.reference(return_picks=True)
        output = self.reference(picks=self.recent)
        return (output * 1.5 if self.mode == "broken" else output), self.recent

    def __call__(self):
        return self.run()[0]


class NSASameIndexTests(unittest.TestCase):
    def cases(self, mode):
        import sys
        from functools import partial
        from unittest import mock
        import benchmark
        import native_backends as nb

        n = 2048  # 32 个 64-token 块，top-16 不能覆盖全部
        argv = ["benchmark.py", "--device", "cpu", "--suite", "causal", "--methods", "nsa",
                "--impls", "nsa-triton", "--heads", "2", "--kv-heads", "1", "--head-dim", "16",
                "--nsa-window", "64", "--lengths", str(n)]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(nb, "make_triton_nsa", partial(FakeTritonNSA, mode=mode)):
            args = benchmark.parse_args()
            return list(benchmark.make_cases(args, n, torch.device("cpu"), torch.float32, "causal"))

    def test_hardware_row_is_judged_on_its_own_block_table(self):
        case, = self.cases("own")
        self.assertEqual((case.port, case.check_scope), ("upstream_triton+fake", "same_indices"))
        self.assertTrue(case.check_passed)
        self.assertEqual(case.selection_agreement, 1.0)
        # 选块与参考不同但主算子正确：判定通过，一致率单独反映差异。
        case, = self.cases("recent")
        self.assertTrue(case.check_passed)
        self.assertLess(case.max_abs, 1e-5)
        self.assertLess(case.selection_agreement, 1.0)

    def test_wrong_output_fails_the_check(self):
        case, = self.cases("broken")
        self.assertIs(case.check_passed, False)
        self.assertGreater(case.max_abs, 1e-2)


class TimingScopeAndDensityTests(unittest.TestCase):
    def test_factorized_rearrangement_runs_inside_the_timed_call(self):
        from unittest import mock
        torch.manual_seed(2)
        n = 256
        q, k, v = torch.randn(n, 4, 16), torch.randn(n, 2, 16), torch.randn(n, 2, 16)
        strided = SparseTransformerFactorized(q, k, v, 32, 8, "strided", block_size=32)
        with mock.patch.object(strided, "_columns", wraps=strided._columns) as columns:
            strided()
        self.assertEqual(columns.call_count, 3)      # Q、K、V 每次调用都重排
        fixed = SparseTransformerFactorized(q, k, v, 32, 8, "fixed", block_size=32)
        with mock.patch.object(fixed, "_segment_tails", wraps=fixed._segment_tails) as tails:
            fixed()
        self.assertEqual(tails.call_count, 2)        # K、V 的段尾每次调用都重新抽取
        # 构造之后改动输入，下一次调用必须看到新值：说明没有缓存重排后的副本。
        before = strided()
        k[1::32] += 3.0
        self.assertFalse(torch.allclose(strided()[64:], before[64:]))

    def test_tile_area_is_clipped_to_the_sequence(self):
        from flex_backends import block_mask, tile_area
        causal = lambda b, h, qi, ki: ki <= qi
        # 长度是 tile 的整数倍：每个 tile 按完整 128² 计。
        self.assertEqual(tile_area(block_mask(causal, 512, None, "cpu", 128)), 10 * 128 * 128)
        # 比一个 tile 短：只计实际的 32×32，而不是 128×128。
        self.assertEqual(tile_area(block_mask(causal, 32, None, "cpu", 128)), 32 * 32)
        self.assertEqual(tile_area(block_mask(causal, 32, None, "cpu", 128), batch=128), 128 * 32 * 32)
        # 末尾不满一个 tile：192 = 128 + 64，三个 tile 的面积是 128² + 64·128 + 64²。
        self.assertEqual(tile_area(block_mask(causal, 192, None, "cpu", 128)), 128 * 128 + 64 * 128 + 64 * 64)
        # 默认参数下 256 token 的 strided：逻辑上很稀疏，密度不应再出现几十倍的虚高。
        q, k, v = torch.randn(256, 2, 16), torch.randn(256, 1, 16), torch.randn(256, 1, 16)
        op = SparseTransformerFactorized(q, k, v, 128, 16, "strided")
        self.assertLess(op.density, 1.0)
        self.assertAlmostEqual(op.density, 0.75 + 128 * 2 * 2 / 256**2, places=6)


class SavedDataTests(unittest.TestCase):
    def test_benchmark_saves_samples_and_metadata_and_plot_exports_tables(self):
        import csv
        import json
        import sys
        import tempfile
        from pathlib import Path
        from unittest import mock
        import benchmark
        import plot_results

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "results" / "demo_causal.csv"
            argv = ["benchmark.py", "--device", "cpu", "--suite", "causal", "--impls", "torch",
                    "--methods", "dense", "sparse-transformer", "--heads", "2", "--kv-heads", "1",
                    "--head-dim", "16", "--lengths", "256", "512", "--warmup", "0", "--repeat", "4",
                    "--out", str(out)]
            with mock.patch.object(sys, "argv", argv), mock.patch("builtins.print"):
                benchmark.main()
            def read(path):
                with open(path, encoding="utf-8-sig") as stream:
                    return list(csv.DictReader(stream))

            summary = read(out)
            self.assertEqual(len(summary), 6)        # 2 个长度 × (dense + strided + fixed)
            for row in summary:
                self.assertLessEqual(float(row["min_ms"]), float(row["median_ms"]))
                self.assertLessEqual(float(row["median_ms"]), float(row["max_ms"]))
                self.assertGreaterEqual(float(row["std_ms"]), 0.0)
            samples = read(out.parent / "raw" / "demo_causal_samples.csv")
            self.assertEqual(len(samples), 6 * 4)
            first = [float(r["ms"]) for r in samples[:4]]
            self.assertAlmostEqual(sorted(first)[1] / 2 + sorted(first)[2] / 2, float(summary[0]["median_ms"]), places=4)
            meta = json.loads((out.parent / "raw" / "demo_causal_meta.json").read_text(encoding="utf8"))
            self.assertEqual(meta["args"]["lengths"], [256, 512])
            self.assertEqual(meta["torch"], torch.__version__)

            figures = Path(folder) / "figures"
            # raw/ 下的采样文件即使被一起传进来也会被跳过，不会破坏分组。
            argv = ["plot_results.py", str(out), str(out.parent / "raw" / "demo_causal_samples.csv"),
                    "--out", str(figures), "--no-figures"]
            with mock.patch.object(sys, "argv", argv), mock.patch("builtins.print"):
                plot_results.main()
            wide = read(next((figures / "data").glob("latency_*.csv")))
            self.assertEqual([row["length"] for row in wide], ["256", "512"])
            self.assertEqual(len(wide[0]), 1 + 3)    # length + 三条曲线
            self.assertAlmostEqual(float(wide[0]["dense/sdpa [dense_baseline]"]), float(summary[0]["median_ms"]))
            long = read(figures / "data" / "all_rows_long.csv")
            self.assertEqual(len(long), 6)
            self.assertEqual(long[0]["speedup_vs_dense"], "1.0")
            self.assertTrue(all(row["series"] and row["is_reference"] in ("True", "False") for row in long))
            self.assertFalse(list(figures.glob("*.png")))

    def test_legacy_csv_without_timing_scope_is_not_labelled_fixed_index(self):
        import csv
        import plot_results
        from pathlib import Path
        # 只有 timing_scope 明确是固定索引时才加标记；缺列、空值、完整单层都不加。
        base = dict(method="minimax-msa", variant="v1-block-max", implementation="freetoken_triton")
        fixed = dict(base, timing_scope="attention_with_precomputed_indices", index_source="freetoken_triton")
        self.assertIn("(fixed idx: freetoken_triton)", plot_results.label(fixed))
        for row in (base, dict(base, timing_scope=""), dict(base, timing_scope="preprojected_layer_attention")):
            self.assertNotIn("fixed idx", plot_results.label(row))
        results = Path(__file__).parent / "results"
        legacy = [results / "rtx5070ti_comparison.csv", results / "rtx5070ti_native.csv"]
        if not all(path.exists() for path in legacy):
            self.skipTest("legacy results not present")
        # 目录里实际保存的两张旧主表：直接读出的原始行和经过 load() 的行都不应带标记。
        raw = []
        for path in legacy:
            with open(path, encoding="utf-8-sig") as stream:
                raw += list(csv.DictReader(stream))
        rows, _ = plot_results.load(legacy)
        self.assertEqual(len(rows), len(raw))
        self.assertNotIn("timing_scope", raw[0])
        for row in raw + rows:
            self.assertNotIn("fixed idx", plot_results.label(row))
        self.assertIn("dense/sdpa [dense_baseline]", {plot_results.label(row) for row in rows})


if __name__ == "__main__":
    unittest.main()
