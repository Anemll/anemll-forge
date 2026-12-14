"""Shape-contract checks for the standalone BVH exporter graph."""
import unittest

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


if __name__ == "__main__":
    unittest.main()
