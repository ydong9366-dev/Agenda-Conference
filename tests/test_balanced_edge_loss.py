import unittest

import torch

from ExperimentDy.train_cached_vgae import reduce_edge_loss


class BalancedEdgeLossTests(unittest.TestCase):
    def test_equal_class_contributions_and_gradients(self):
        losses = torch.tensor([2., 1., 1., 1., 1., 1.], requires_grad=True)
        labels = [1, 0, 0, 0, 0, 0]
        result = reduce_edge_loss(losses, labels, True)
        self.assertAlmostEqual(result.item(), 1.5)
        result.backward()
        self.assertAlmostEqual(losses.grad[0].item(), 0.5)
        self.assertAlmostEqual(losses.grad[1:].sum().item(), 0.5)

    def test_default_is_original_mean(self):
        values = torch.tensor([2., 1., 1.])
        self.assertTrue(torch.equal(reduce_edge_loss(values, [1, 0, 0]), values.mean()))

    def test_single_class_rejected_only_when_balanced(self):
        values = torch.tensor([1., 2.])
        with self.assertRaises(ValueError):
            reduce_edge_loss(values, [0, 0], True)
        self.assertEqual(reduce_edge_loss(values, [0, 0]).item(), 1.5)


if __name__ == '__main__':
    unittest.main()
