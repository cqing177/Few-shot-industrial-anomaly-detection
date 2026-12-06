"""CPU feature wiring regression; no checkpoints, images or CUDA required."""
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from joint_features import JointExtractor, SPECS, check_features
from multilayer import LayerExtractor
from multiscale import ScaleExtractor, resize_hw


class FakeModel:
    def __init__(self):
        self.calls = []

    def get_intermediate_layers(self, x, n=1, norm=True):
        layers = [11] if n == 1 else list(n)
        self.calls.append((tuple(layers), norm, tuple(x.shape)))
        count = (x.shape[-2] // 14) * (x.shape[-1] // 14)
        # Spatially varying norms catch normalization-before-interpolation regressions.
        p = torch.arange(count, dtype=torch.float32)[:, None]
        d = torch.arange(384, dtype=torch.float32)[None, :]
        return tuple(((torch.sin(p * .019 + d * .017 + i) + 1.7)
                      * (1 + p.remainder(7)))[None] for i in layers)


def extractor():
    model = FakeModel()
    e = JointExtractor.__new__(JointExtractor)
    e.views = {}
    for edge in (448, 672):
        def prepare(im, edge=edge):
            rh, rw = resize_hw(*im.shape[:2], edge)
            grid = rh // 14, rw // 14
            return torch.zeros(3, grid[0] * 14, grid[1] * 14), grid
        e.views[edge] = SimpleNamespace(
            model=model, device="cpu", prepare_image=prepare,
            extract_features=lambda x: model.get_intermediate_layers(x[None])[0][0].numpy(),
            compute_background_mask=lambda raw, grid, **kw: raw[:, 0] > 4)
    return e, model


class JointTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.e, self.model = extractor()
        self.image = np.zeros((123, 150, 3), dtype=np.uint8)

    def test_original_scale_branches_reproduced(self):
        old = ScaleExtractor.__new__(ScaleExtractor)
        old.views = self.e.views
        for v in ("single448", "single672", "fused448_672"):
            with self.subTest(variant=v):
                got, raw, grid, meta = self.e.extract(self.image, v)
                expected, old_raw, old_grid, old_meta = old.extract(self.image, v)
                np.testing.assert_allclose(got, expected, rtol=0, atol=1e-6)
                np.testing.assert_array_equal(raw, old_raw)
                self.assertEqual((grid, meta), (old_grid, old_meta))

    def test_original_multilayer_branch_reproduced(self):
        old = LayerExtractor.__new__(LayerExtractor)
        old.view = self.e.views[448]
        got = self.e.extract(self.image, "ml6912")
        expected = old.extract(self.image, "ml6912")
        np.testing.assert_array_equal(got[0], expected[0])
        np.testing.assert_array_equal(got[1], expected[1])
        self.assertEqual(got[2], expected[2])

    def test_joint_two_forwards_and_exact_indices(self):
        self.e.extract(self.image, "ml6912_448_672")
        self.assertEqual(len(self.model.calls), 2)
        self.assertTrue(all(c[:2] == ((5, 8, 11), True) for c in self.model.calls))
        self.assertEqual([c[2][-2] for c in self.model.calls], [448, 672])

    def test_672_uses_one_forward(self):
        self.e.extract(self.image, "ml6912_672")
        self.assertEqual(len(self.model.calls), 1)
        self.assertEqual(self.model.calls[0][0], (5, 8, 11))

    def test_high_mask_raw_source_and_grid_shared(self):
        results = [self.e.extract(self.image, v) for v in
                   ("single672", "fused448_672", "ml6912_672", "ml6912_448_672")]
        for result in results[1:]:
            np.testing.assert_array_equal(result[1], results[0][1])
            self.assertEqual(result[2], results[0][2])
        for v in SPECS:
            f, raw, grid, _ = self.e.extract(self.image, v)
            np.testing.assert_array_equal(self.e.mask(raw, grid, v), raw[:, 0] > 4)

    def test_fused_unit_vectors_and_faiss_layout(self):
        for v in ("fused448_672", "ml6912", "ml6912_672", "ml6912_448_672"):
            f, _, grid, _ = self.e.extract(self.image, v)
            self.assertEqual(f.shape, (grid[0] * grid[1], 384))
            self.assertEqual(f.dtype, np.float32)
            self.assertTrue(f.flags.c_contiguous)
            np.testing.assert_allclose(np.linalg.norm(f, axis=1), 1., atol=1e-6)

    def test_invalid_features_rejected(self):
        for value in (np.zeros((1, 384)), np.full((1, 384), np.nan), np.ones((1, 2))):
            with self.assertRaises(ValueError):
                check_features(value, (1, 1))

    def test_bad_variant_or_image_rejected(self):
        with self.assertRaises(ValueError): self.e.extract(self.image, "unknown")
        with self.assertRaises(ValueError): self.e.extract(None, "single448")


if __name__ == "__main__":
    unittest.main()
