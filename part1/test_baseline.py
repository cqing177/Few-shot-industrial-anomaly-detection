"""Small mathematical checks, not substitute for real VisA evaluation."""
import unittest
import numpy as np
from sklearn.metrics import roc_auc_score
from baseline import exact_pixel_auc, predict, prepare_manifest
import tempfile
from pathlib import Path


class BaselineTests(unittest.TestCase):
    def test_auc_ties_and_normal_images(self):
        scores = [np.array([0., .5, .5, 1.]), np.array([0., .5, 1.])]
        labels = [np.array([0, 1, 0, 1], bool), np.zeros(3, bool)]
        self.assertAlmostEqual(exact_pixel_auc(lambda: iter(zip(scores, labels))),
                               roc_auc_score(np.concatenate(labels), np.concatenate(scores)))

    def test_local_defect_and_nearest_template(self):
        normal = np.zeros((56, 56, 3), np.float32)
        self.assertEqual(predict(normal, [normal])[1], 0)
        defective = normal.copy(); defective[20:30, 20:30] = 1
        amap, score, nearest = predict(defective, [np.ones_like(normal), normal])
        self.assertEqual(nearest, 1)
        self.assertGreater(score, 0)
        self.assertGreater(amap[25, 25], amap[0, 0])

    def test_calibration_exclusion(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as name:
            root = Path(name); folder = root/'candle/train/good'; folder.mkdir(parents=True)
            for i in range(60): (folder/f'{i:04d}.JPG').touch()
            for shots in [1,2,4,8]:
                for seed in [0,1,2]:
                    m = prepare_manifest(root, 'candle', shots, seed, 448)
                    self.assertEqual(len(m['calibration']), 20)
                    self.assertEqual(len(m['references']), shots)
                    self.assertFalse(set(m['calibration']) & set(m['references']))


if __name__ == '__main__': unittest.main()
