import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'external/AnomalyDINO-main'))
from official_evaluation import evaluate_run, summary_rows, METRICS
from src.utils import get_dataset_info


class EvaluationTests(unittest.TestCase):
    def test_official_files_and_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data, folder = root / 'data', root / 'run'
            folder.mkdir()
            rows = []
            for group in ['good', 'bad']:
                image = data / 'candle/test' / group / '001.JPG'
                image.parent.mkdir(parents=True)
                Image.fromarray(np.zeros((28, 28, 3), np.uint8)).save(image)
                mask = np.zeros((28, 28), np.uint8)
                mask[:14, :14] = 255
                if group == 'bad':
                    gt = data / 'candle/ground_truth/bad/001.png'
                    gt.parent.mkdir(parents=True)
                    Image.fromarray(mask).save(gt)
                patches = np.zeros((2, 2), dtype=float)
                if group == 'bad':
                    patches[0, 0] = 1
                np.savez(folder / f'{group}.npz', patch_distances=patches)
                rows.append(dict(file=f'candle/test/{group}/001.JPG', map=f'{group}.npz',
                                 original_height=28, original_width=28))
            result = evaluate_run(data, folder, rows, 'candle', 0)
            self.assertEqual(result['image_auroc'], 1)
            self.assertEqual(result['image_f1_max'], 1)
            self.assertGreater(result['pixel_auroc'], 0.9)
            self.assertEqual(set(result), set(METRICS[:6]))
            self.assertTrue((folder / 'official_metrics/metrics_seed=0.json').exists())
            self.assertFalse(list(folder.glob('official_eval_*')))

    def test_summary_requires_three_seeds_and_equal_categories(self):
        rows = [dict(category=c, shots=1, seed=s, **{k: v for k in METRICS})
                for c, v in [('a', 0.2), ('b', 0.8)] for s in [0, 1, 2]]
        summary = summary_rows(rows, ['a', 'b'])
        macro = next(r for r in summary if r['category']=='six_category_macro' and r['shots']==1)
        self.assertAlmostEqual(macro['image_auroc_mean'], 0.5)
        self.assertEqual(macro['image_f1_max_std_population'], 0)
        incomplete = summary_rows(rows[:-1], ['a', 'b'])
        macro = next(r for r in incomplete if r['category']=='six_category_macro' and r['shots']==1)
        self.assertEqual(macro['status'], 'incomplete')
        self.assertEqual(macro['pixel_auroc_mean'], '')

    def test_required_categories(self):
        self.assertEqual(get_dataset_info('VisA', 'agnostic')[0],
                         ['candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum'])
