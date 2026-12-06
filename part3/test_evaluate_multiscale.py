"""CPU tests for resume integrity, class-balanced summaries and decision metrics."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
import evaluate_multiscale as e


class EvaluationTests(unittest.TestCase):
    def test_inference_resume_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);data=p/'predictions.csv';data.write_text('original')
            self.assertFalse(e.verify_inference(p,'id'))
            e.atomic_json(p/'inference_complete.json',dict(contract_id='id',artifacts={'predictions.csv':e.digest(data)}))
            self.assertTrue(e.verify_inference(p,'id'))
            data.write_text('modified')
            with self.assertRaises(AssertionError): e.verify_inference(p,'id')

    def test_six_category_macro_then_seed_std(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            for i,c in enumerate(e.CATEGORIES):
                for seed in range(3):
                    folder=p/'single448'/c/f'1shot_seed{seed}';folder.mkdir(parents=True)
                    r=dict(category=c,shots=1,seed=seed,variant='single448')
                    r.update({m:i+seed*.1 for m in e.METRICS})
                    e.atomic_json(folder/'metrics.json',r);e.seal_run(folder,'id')
            e.summarize(p,'id')
            rows=e.read_csv(p/'summary.csv')
            macro=next(r for r in rows if r['variant']=='single448' and r['category']=='six_category_macro' and r['shots']=='1')
            self.assertEqual(macro['status'],'complete')
            self.assertAlmostEqual(float(macro['image_auroc_mean']),2.6)
            self.assertAlmostEqual(float(macro['image_auroc_std_population']),float(np.std([2.5,2.6,2.7])))
            incomplete=next(r for r in rows if r['variant']=='single672')
            self.assertEqual(incomplete['image_auroc_mean'],'')

    def test_area_boundaries_and_calibrated_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);rows=[]
            for i,(count,decision,score) in enumerate([(10,'OK',.2),(100,'NG',.8),(101,'NG',.9)]):
                mask=np.zeros(10000,dtype='uint8');mask[:count]=255
                Image.fromarray(mask.reshape(100,100)).save(p/f'{i}.png')
                rows.append(dict(file=str(i),mask=f'{i}.png',label=1,decision=decision,score=score))
            rows += [dict(label=0,decision='OK',score=.1),dict(label=0,decision='NG',score=.6)]
            with patch.object(e,'DATA',p): result,areas=e.decision_metrics(rows)
            self.assertEqual([r['area_group'] for r in areas],['tiny','small','larger'])
            self.assertEqual(result['fpr_calibrated'],.5)
            self.assertAlmostEqual(result['fnr_calibrated'],1/3)
            self.assertEqual(result['tiny_recall'],0.)
            self.assertEqual(result['small_recall'],1.)
            self.assertAlmostEqual(result['fnr_at_fpr05_test_roc'],1/3)


if __name__=='__main__': unittest.main()
