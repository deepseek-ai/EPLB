"""Regression checks for greedy, capacity-constrained pack assignment."""
import unittest

import torch

from eplb import balanced_packing


class TestBalancedPacking(unittest.TestCase):
    def test_matches_greedy_scan(self):
        generator = torch.Generator().manual_seed(42)
        for weights, packs in [
            (torch.tensor([[2**24, 2**24, 1, 1, 1, 1]], dtype=torch.float32), 2),
            (torch.zeros(2, 12), 3),
            (torch.ones(2, 12), 4),
            (torch.rand(3, 64, generator=generator), 8),
            (torch.rand(32, 2, generator=generator).T, 4),
        ]:
            placement, rank = balanced_packing(weights, packs)
            capacity = weights.size(1) // packs
            order = weights.sort(-1, descending=True).indices
            for i, row in enumerate(order.tolist()):
                totals = torch.zeros(packs, dtype=weights.dtype)
                counts = [0] * packs
                for group in row:
                    eligible = [p for p in range(packs) if counts[p] < capacity]
                    expected = min(eligible, key=lambda p: totals[p].item())
                    self.assertEqual(placement[i, group].item(), expected)
                    self.assertEqual(rank[i, group].item(), counts[expected])
                    totals[expected] += weights[i, group]
                    counts[expected] += 1
                self.assertEqual(counts, [capacity] * packs)


if __name__ == "__main__":
    unittest.main()
