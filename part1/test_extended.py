import ast
from bisect import bisect
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score, average_precision_score
from PIL import Image
from baseline import GPUDetector, predict_cpu_reference, CATEGORIES, run, summarize
from gpu_metrics import image_metrics, pixel_metrics
from experiment import summary_rows, METRICS, ensure_contract, seal_run, verified_complete


class MetricTests(unittest.TestCase):
    def test_image_metrics_ties(self):
        labels=[0,1,0,1,1,0]; scores=[.1,.2,.2,.8,.9,.5]
        result=image_metrics(labels,scores)
        self.assertAlmostEqual(result['image_auroc'],roc_auc_score(labels,scores),places=12)
        self.assertAlmostEqual(result['image_ap'],average_precision_score(labels,scores),places=12)

    def test_pixel_metrics_against_sklearn_and_official_pro(self):
        # Multiple unequal-size regions and a completely normal image; ties.
        rng=np.random.default_rng(72)
        masks=np.zeros((3,12,12),bool)
        masks[0,1:3,1:3]=True; masks[0,7:11,7:11]=True; masks[1,2:5,3:7]=True
        for case in ['random','perfect','constant','inverted']:
            maps=rng.integers(0,8,size=masks.shape).astype(np.float32)/8
            if case=='perfect': maps=masks.astype(np.float32)
            if case=='constant': maps[:]=0.5
            if case=='inverted': maps=(~masks).astype(np.float32)
            got=pixel_metrics(lambda: iter(zip(maps,masks)))
            self.assertAlmostEqual(got['pixel_auroc'],roc_auc_score(masks.ravel(),maps.ravel()),places=10)
            self.assertAlmostEqual(got['pixel_ap'],average_precision_score(masks.ravel(),maps.ravel()),places=10)
            official=Path(__file__).parents[1]/'external/AnomalyDINO-main/src/post_eval.py'
            tree=ast.parse(official.read_text(encoding='utf-8'))
            functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['compute_pro','trapezoid']]
            namespace={'np':np,'label':label,'bisect':bisect}
            exec(compile(ast.Module(body=functions,type_ignores=[]),str(official),'exec'),namespace)
            x,y=namespace['compute_pro'](list(maps),list(masks))
            expected=namespace['trapezoid'](x,y,x_max=.30)/.30
            self.assertAlmostEqual(got['pixel_aupro_030'],expected,places=6,msg=case)

    def test_gpu_cpu_agreement(self):
        rng=np.random.default_rng(11)
        refs=[rng.random((56,70,3),dtype=np.float32) for _ in range(2)]
        image=rng.random((56,70,3),dtype=np.float32)
        cpu=predict_cpu_reference(image,refs)
        gpu=GPUDetector(refs)(image)
        np.testing.assert_allclose(cpu[0],gpu[0],atol=2e-6,rtol=2e-6)
        self.assertAlmostEqual(cpu[1],gpu[1],places=6)
        self.assertEqual(cpu[2],gpu[2])


class SummaryTests(unittest.TestCase):
    def records(self):
        return [dict(category=c,shots=1,seed=s,**{m:float(i+s)/10 for m in METRICS})
                for i,c in enumerate(CATEGORIES) for s in [0,1,2]]

    def test_equal_weight_and_seed_std(self):
        rows=summary_rows(self.records(),CATEGORIES)
        macro=next(r for r in rows if r['category']=='six_category_macro' and r['shots']==1)
        self.assertEqual(macro['status'],'complete')
        self.assertAlmostEqual(macro['image_auroc_mean'],.35)
        self.assertAlmostEqual(macro['image_auroc_std_population'],np.std([.25,.35,.45]))
        cat=next(r for r in rows if r['category']=='candle' and r['shots']==1)
        self.assertAlmostEqual(cat['image_ap_mean'],.1)

    def test_missing_and_duplicate(self):
        records=self.records(); records.pop()
        rows=summary_rows(records,CATEGORIES)
        macro=next(r for r in rows if r['category']=='six_category_macro' and r['shots']==1)
        self.assertEqual(macro['status'],'incomplete')
        self.assertEqual(macro['seeds_completed'],2)
        self.assertEqual(macro['image_auroc_mean'],'')
        self.assertEqual(len(rows),28)
        with self.assertRaises(ValueError): summary_rows(records+[records[0]],CATEGORIES)


class ResumeTests(unittest.TestCase):
    def test_end_to_end_synthetic_gpu(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temp:
            base=Path(temp); data=base/'data'; output=base/'results'
            for sub in ['train/good','test/good','test/bad','ground_truth/bad']:
                (data/'candle'/sub).mkdir(parents=True)
            for i in range(24):
                image=np.full((56,70,3),80+i%3,np.uint8)
                Image.fromarray(image).save(data/'candle/train/good'/f'{i:03d}.png')
            for i in range(3):
                normal=np.full((56,70,3),80+i,np.uint8)
                defective=normal.copy(); defective[20:28,30:40]=220
                mask=np.zeros((56,70),np.uint8); mask[20:28,30:40]=255
                Image.fromarray(normal).save(data/'candle/test/good'/f'{i:03d}.png')
                Image.fromarray(defective).save(data/'candle/test/bad'/f'{i:03d}.png')
                Image.fromarray(mask).save(data/'candle/ground_truth/bad'/f'{i:03d}.png')
            contract=ensure_contract(output,data,['candle'],56,'cuda:0',torch.cuda.get_device_name(0))
            result=run(data,output,'candle',1,0,56,'cuda:0',contract)
            self.assertEqual(result['test_images'],6)
            self.assertEqual(result['image_auroc'],1)
            self.assertGreater(result['peak_gpu_memory_mb'],0)
            folder=output/'candle/1shot_seed0'
            self.assertTrue(verified_complete(folder,contract))
            self.assertEqual(len(list((folder/'examples').glob('*.png'))),5)
            summarize(output,contract)
            self.assertIn('incomplete',(output/'summary.csv').read_text(encoding='utf-8-sig'))

    def test_fingerprint_and_output_corruption(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temp:
            base=Path(temp); data=base/'data'; output=base/'results'
            for sub in ['train/good','test/good','test/bad','ground_truth/bad']:
                folder=data/'candle'/sub; folder.mkdir(parents=True)
                (folder/('a.png' if 'ground_truth' in sub else 'a.JPG')).write_bytes(b'original')
            first=ensure_contract(output,data,['candle'],448,'cuda:0','test-gpu')
            self.assertEqual(first,ensure_contract(output,data,['candle'],448,'cuda:0','test-gpu'))
            with self.assertRaises(ValueError): ensure_contract(output,data,['candle'],224,'cuda:0','test-gpu')
            (data/'candle/train/good/a.JPG').write_bytes(b'modified')
            with self.assertRaises(ValueError): ensure_contract(output,data,['candle'],448,'cuda:0','test-gpu')
            run=output/'candle/1shot_seed0'; run.mkdir(parents=True)
            self.assertFalse(verified_complete(run,first))
            (run/'metrics.json').write_text('{}')
            seal_run(run,first)
            self.assertTrue(verified_complete(run,first))
            (run/'metrics.json').write_text('{"changed":true}')
            with self.assertRaises(ValueError): verified_complete(run,first)


if __name__=='__main__': unittest.main()
