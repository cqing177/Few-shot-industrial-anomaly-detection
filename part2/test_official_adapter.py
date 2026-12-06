"""Adapter equivalence tests with toy features; no DINOv2 weights or GPU work."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'external/AnomalyDINO-main'))
from src.detection import run_anomaly_detection


class ToyFeatures:
    def prepare_image(self, image):
        return image, (2, 2)

    def extract_features(self, image):
        base = np.array([image.mean()/255, 0.2, 0.5, 0.7], dtype=np.float32)
        return np.stack([base + i*0.01 for i in range(4)])

    def compute_background_mask(self, features, grid, threshold, masking_type):
        return np.random.random(len(features)) > 0.5 if masking_type else np.ones(len(features), dtype=bool)


class OfficialAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for group, values in [('train/good', [70, 110, 150]), ('test/good', [80]), ('test/bad', [200])]:
            folder = self.root / 'toy' / group
            folder.mkdir(parents=True)
            for i, value in enumerate(values):
                cv2.imwrite(str(folder / f'{i:02d}.png'), np.full((28, 28, 3), value, dtype=np.uint8))

    def invoke(self, **options):
        np.random.seed(123)
        with patch('src.detection.torch.cuda.synchronize'), \
                patch('src.detection.torch.cuda.reset_peak_memory_stats'), \
                patch('src.detection.torch.cuda.max_memory_allocated', return_value=0), \
                patch('src.detection.torch.cuda.max_memory_reserved', return_value=0):
            return run_anomaly_detection(ToyFeatures(), 'toy', str(self.root), 1,
                                         {'toy': ['bad']}, str(self.root / 'output'),
                                         save_examples=False, masking=True, rotation=True,
                                         faiss_on_cpu=True, save_patch_dists=False, **options)

    def test_explicit_reference_and_calibration_preserve_test_predictions(self):
        original_maps, adapted_maps = {}, {}
        def receive_original(**row):
            original_maps[row['sample']] = row['anomaly_map'].copy()
        def receive_adapted(**row):
            adapted_maps[row['sample']] = row['anomaly_map'].copy()
        original, _, _ = self.invoke(prediction_callback=receive_original)
        stats = {}
        adapted, _, _ = self.invoke(reference_filenames=['00.png'], calibration_filenames=['01.png'],
                                     prediction_callback=receive_adapted, run_stats=stats,
                                     full_pipeline_timing=True)
        self.assertEqual(stats['memory_bank_patches'], 8 * 4)
        self.assertEqual(stats['reference_filenames'], ['00.png'])
        self.assertIn('calibration/01.png', adapted)
        for key, score in original.items():
            self.assertEqual(score, adapted[key])
            np.testing.assert_array_equal(original_maps[key], adapted_maps[key])

    def test_calibration_cannot_enter_bank(self):
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            self.invoke(reference_filenames=['00.png'], calibration_filenames=['00.png'])

    def test_wrong_reference_count_rejected(self):
        with self.assertRaisesRegex(ValueError, 'match n_ref_samples'):
            self.invoke(reference_filenames=['00.png', '01.png'])


if __name__ == '__main__':
    unittest.main()
