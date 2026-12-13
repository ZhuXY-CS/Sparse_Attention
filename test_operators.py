"""Check the PPT patterns and the shared sparse gather against independent oracles."""
import unittest

import torch
import torch.nn.functional as F

from operators import (
    acc_vit_gates, acc_vit_plan, attend, bigbird_plan, causal_plan, msa,
    msa_attention_from_blocks, msa_block_ids, msa_selected_blocks, nsa, partition_windows,
)
from operators import run_fixed, sparse_transformer_plan


class AttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(min(4, torch.get_num_threads()))
        torch.manual_seed(91)

    def test_gather_matches_dense_sdpa_on_same_mask(self):
        n, h, g, d = 13, 4, 2, 16
        q, k, v = torch.randn(n, h, d), torch.randn(n, g, d), torch.randn(n, g, d)
        plan = sparse_transformer_plan(n, q.device, 4, 2, "strided")
        visible = torch.zeros(n, n, dtype=torch.bool)
        rows = torch.arange(n)[:, None].expand_as(plan.indices[:, 0])
        ok = plan.visible[:, 0]
        visible[rows[ok], plan.indices[:, 0][ok]] = True
        expected = F.scaled_dot_product_attention(q.transpose(0, 1), k.repeat_interleave(2, 1).transpose(0, 1),
                                                 v.repeat_interleave(2, 1).transpose(0, 1),
                                                 attn_mask=visible).transpose(0, 1)
        torch.testing.assert_close(attend(q, k, v, plan, 4), expected)

    def test_sparse_transformer_edges_have_no_duplicates(self):
        for name, expected in (("strided", [1, 5, 6, 7, 8, 9]), ("fixed", [2, 3, 6, 7, 8, 9])):
            plan = sparse_transformer_plan(13, torch.device("cpu"), 4, 2, name)
            self.assertEqual(sorted(plan.indices[9, 0][plan.visible[9, 0]].tolist()), expected)

    def test_bigbird_global_rows_and_causal_mask(self):
        full, other = bigbird_plan(32, 2, torch.device("cpu"), 4, 1, False, 28)
        self.assertEqual(full.rows.tolist(), [0, 1, 2, 3, 28, 29, 30, 31])
        self.assertTrue(full.visible.all().item())
        self.assertEqual(sorted(torch.cat((full.rows, other.rows)).tolist()), list(range(32)))
        for branch in bigbird_plan(32, 2, torch.device("cpu"), 4, 1, True, 28):
            bad = (branch.indices > branch.rows[:, None, None]) & branch.visible
            self.assertFalse(bad.any().item())

    def test_bigbird_random_link_adds_one_nonlocal_block(self):
        full, other = bigbird_plan(32, 2, torch.device("cpu"), 4, 1, False, 28)
        row = (other.rows == 12).nonzero().item()  # query block 3
        for idx, valid in zip(other.indices[row], other.visible[row]):
            linked_blocks = set((idx[valid] // 4).tolist())
            fixed = {0, 2, 3, 4, 7}
            self.assertTrue(fixed <= linked_blocks)
            self.assertEqual(len(linked_blocks - fixed), 1)
            self.assertTrue((linked_blocks - fixed) <= {1, 5, 6})
        again = bigbird_plan(32, 2, torch.device("cpu"), 4, 1, False, 28)
        torch.testing.assert_close(other.indices, again[1].indices)

    def test_acc_vit_windows_and_phases(self):
        for dilation in (1, 2, 4):
            windows = partition_windows(16, 4, dilation, torch.device("cpu"))
            self.assertEqual(windows.flatten().sort().values.tolist(), list(range(256)))
            self.assertEqual(windows[0, :4].tolist(), [0, dilation, 2*dilation, 3*dilation])

    def test_acc_vit_relative_bias_uses_dilated_coordinates(self):
        # Within the dilation-2 top-left window, one horizontal grid step is 2 pixels.
        table = torch.zeros(1, 1, 3, 3)
        table[0, 0, 1, 2] = 2
        plan, = acc_vit_plan(4, 2, [2], torch.device("cpu"), False, table)
        self.assertEqual(plan.indices[0, 0].tolist(), [0, 2, 8, 10])
        torch.testing.assert_close(plan.bias[0, 0], torch.tensor([0.0, 2.0, 0.0, 0.0]))
        q = torch.zeros(16, 1, 1)
        v = torch.zeros_like(q)
        v[2] = 1
        expected = torch.tensor([0.0, 2.0, 0.0, 0.0]).softmax(0)[1]
        torch.testing.assert_close(attend(q, q, v, plan, 4)[0, 0, 0], expected)

    def test_acc_vit_gate_normalizes_across_branches_and_uses_features(self):
        features = torch.tensor([[[1.0]], [[-1.0]]])
        gates = acc_vit_gates(features, torch.tensor([[1.0], [-1.0]]), torch.zeros(2), 2)
        torch.testing.assert_close(gates.sum(dim=0), torch.ones_like(features))
        self.assertGreater(gates[0, 0].item(), gates[1, 0].item())
        self.assertLess(gates[0, 1].item(), gates[1, 1].item())

    def test_minimax_uses_max_pool_and_reserves_the_local_block(self):
        query = torch.tensor([[[1.0], [-1.0]]])
        key = torch.tensor([[7.0], [2.0], [5.0], [-6.0], [0.0], [1.0], [999.0]])
        picks = msa_block_ids(query, key, torch.tensor([5]), 2, 2)
        self.assertEqual(picks[0, 0].tolist(), [2, 0])
        self.assertEqual(picks[0, 1].tolist(), [2, 1])

    def test_minimax_reference_accepts_native_sorted_padded_block_ids(self):
        index_q = torch.ones(6, 2, 1)
        index_q[:, 1] = -1
        index_k = torch.tensor([[7.0], [2.0], [5.0], [-6.0], [0.0], [1.0]])
        blocks = msa_selected_blocks(index_q, index_k, chunk=3, block_size=2, top_blocks=2)
        self.assertEqual(blocks.dtype, torch.int32)
        self.assertEqual(blocks[:, 0].tolist(), [[0, -1], [0, -1]])
        self.assertEqual(blocks[:, 5].tolist(), [[0, 2], [1, 2]])
        q = torch.zeros(6, 2, 1)
        v = torch.arange(6, dtype=torch.float32)[:, None, None].expand(-1, 2, 1)
        output = msa_attention_from_blocks(q, q, v, blocks, chunk=3, block_size=2)
        torch.testing.assert_close(output[-1, :, 0], torch.tensor([2.5, 3.5]))

    def test_nsa_extension_keeps_the_selection_branch_before_first_compression(self):
        # 只打开原始 KV 选择 gate。零 Q/K 时每行输出应等于前缀 V 的均值。
        def run(length):
            q = torch.zeros(length, 2, 1)
            k = torch.zeros(length, 1, 1)
            v = torch.arange(length, dtype=torch.float32)[:, None, None]
            pos = torch.arange(length)
            sliding = causal_plan(pos[:, None] - torch.arange(4), pos, length)
            gates = torch.tensor([0.0, 1.0, 0.0]).expand(length, 2, 3)
            w = torch.zeros(32, 1, 1)
            return nsa(q, k, v, sliding, gates, w, w, chunk=8)

        long = run(65)
        for length in (31, 32, 33, 63, 64):
            with self.subTest(length=length):
                short = run(length)
                torch.testing.assert_close(short, long[:length])
                torch.testing.assert_close(short[:, 0, 0], torch.arange(length) / 2)

    def test_causal_suite_ignores_future_values(self):
        n, h, g, d = 64, 4, 2, 8
        q = torch.randn(n, h, d)
        k, v = [torch.randn(n, g, d) for _ in range(2)]
        shift_k, shift_v = k.clone(), v.clone()
        shift_k[39:] += 10
        shift_v[39:] += 10
        qidx, kidx = torch.randn(n, g, 4), torch.randn(n, 4)
        shifted_index = kidx.clone()
        shifted_index[39:] += 10
        plans = bigbird_plan(n, g, q.device, 8, 1, True, 9)
        acc = acc_vit_plan(8, 2, [1, 2], q.device, True)
        gate = torch.rand(n, h, 3)
        pos = torch.arange(n)
        sliding = causal_plan(pos[:, None] - torch.arange(12), pos, n)
        wk, wv = [torch.randn(32, d, d) / 16 for _ in range(2)]
        methods = (
            lambda key, val: run_fixed(q, key, val, plans, 8, "disjoint_rows"),
            lambda key, val: run_fixed(q, key, val, acc, 8, "fused", [0.5, 0.5]),
            lambda key, val: nsa(q, key, val, sliding, gate, wk, wv, 8, select_size=16, top_blocks=3),
        )
        for trial in methods:
            torch.testing.assert_close(trial(k, v)[:39], trial(shift_k, shift_v)[:39])
        torch.testing.assert_close(msa(q, k, v, qidx, kidx, 8, 8, 3)[:39],
                                   msa(q, shift_k, shift_v, qidx, shifted_index, 8, 8, 3)[:39])


if __name__ == "__main__":
    unittest.main()
