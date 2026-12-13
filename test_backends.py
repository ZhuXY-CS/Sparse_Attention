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
            # 短序列下跨步分支的 tile 按完整 BLOCK² 计，总密度可能反而更高，只比较局部分支。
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
        # 4K、默认 span 128 / tile 128：两路合计也应明显低于逐 token mask（实测 0.19、0.11 对 0.52）。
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


if __name__ == "__main__":
    unittest.main()
