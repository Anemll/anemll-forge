"""Shape-contract checks for the standalone BVH exporter graph."""
import unittest

import torch

from model import LeafConditionalBVH, LevelParallelBVH


class LevelParallelBVHTests(unittest.TestCase):
    def test_supported_odd_depths_match_scene_generator_contract(self):
        for depth in (1, 3, 5, 7, 9):
            with self.subTest(depth=depth):
                for model_type in (LevelParallelBVH, LeafConditionalBVH):
                    model = model_type(depth)
                    self.assertEqual(model.leaf_count, 1 << depth)
                    self.assertEqual(model.node_count, (1 << (depth + 1)) - 1)
                    self.assertEqual(len(model.level_offsets), depth + 1)

    def test_rejects_even_and_out_of_range_depths(self):
        for depth in (0, 2, 8, 10):
            with self.subTest(depth=depth):
                for model_type in (LevelParallelBVH, LeafConditionalBVH):
                    with self.assertRaises(ValueError):
                        model_type(depth)

    def test_leaf_aabb_host_reduction_matches_level_masked_output(self):
        for depth in (1, 3, 5, 7, 9):
            with self.subTest(depth=depth):
                leaves = 1 << depth
                nodes = (1 << (depth + 1)) - 1
                centers = (torch.arange(leaves, dtype=torch.float32) - (leaves - 1) / 2) * 4
                triangles = torch.stack((
                    centers - 1, torch.full_like(centers, -1), torch.full_like(centers, -2),
                    centers + 1, torch.full_like(centers, -1), torch.full_like(centers, -2),
                    centers, torch.ones_like(centers), torch.full_like(centers, -2),
                ), dim=1).to(torch.float16)
                node_bounds = torch.zeros((nodes, 6), dtype=torch.float32)
                node_bounds[:, :3] = torch.tensor([centers[0] - 1, -1, -2.1])
                node_bounds[:, 3:] = torch.tensor([centers[-1] + 1, 1, -1.9])
                leaf_start = (1 << depth) - 1
                node_bounds[leaf_start:, :3] = torch.stack((centers - 1, torch.full_like(centers, -1), torch.full_like(centers, -2.1)), dim=1)
                node_bounds[leaf_start:, 3:] = torch.stack((centers + 1, torch.ones_like(centers), torch.full_like(centers, -1.9)), dim=1)
                node_bounds = node_bounds.to(torch.float16)
                ray_x = torch.tensor([centers[0], centers[leaves // 3], centers[-1], 4000], dtype=torch.float16)
                ray_o = torch.stack((ray_x, torch.full_like(ray_x, -0.25), torch.zeros_like(ray_x)), dim=1)
                ray_d = torch.tensor([[0.0, 0.0, -1.0]] * 4, dtype=torch.float16)
                inputs = (ray_o, ray_d, node_bounds, triangles)

                nearest, hit = LevelParallelBVH(depth)(*inputs)
                candidates = LevelParallelBVH(depth, host_reduction=True, leaf_aabb_only=True)(*inputs)
                self.assertEqual(tuple(candidates.shape), (4, leaves))
                reduced = candidates.amin(dim=1, keepdim=True)
                torch.testing.assert_close(reduced, nearest)
                torch.testing.assert_close((reduced < 1.0e4).to(torch.float16), hit)


if __name__ == "__main__":
    unittest.main()
