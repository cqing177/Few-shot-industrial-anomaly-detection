import sys,tempfile,unittest
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,precision_recall_curve
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'external/AnomalyDINO-main'))
from src.post_eval import compute_pro,trapezoid
from external_pixel_metrics import pixel_metrics

class ExternalMetricsTests(unittest.TestCase):
 def test_official_equivalence(self):
  for seed in range(4):
   rng=np.random.default_rng(seed)
   scores=rng.integers(0,7,(3,9,11)).astype(float) if seed%2 else rng.random((3,9,11))
   masks=np.zeros((3,9,11),bool)
   masks[1,1:4,1:4]=True; masks[1,6:8,7:9]=True; masks[2,3:7,3:8]=True
   x,y=compute_pro(list(scores),list(masks))
   expected_pro=trapezoid(x,y,x_max=.3)/.3
   labels=masks.ravel(); values=scores.ravel()
   p,r,_=precision_recall_curve(labels,values)
   expected_f=np.max(np.divide(2*p*r,p+r,out=np.zeros_like(p),where=p+r!=0))
   for chunk in [17,1000]:
    with tempfile.TemporaryDirectory() as temp:
     actual=pixel_metrics(lambda:iter(zip(scores,masks)),temp,chunk)
     self.assertAlmostEqual(actual['pixel_auroc'],roc_auc_score(labels,values),places=12)
     self.assertAlmostEqual(actual['pixel_f1_max'],expected_f,places=12)
     self.assertAlmostEqual(actual['pixel_aupro_030'],expected_pro,delta=1e-7)
     self.assertEqual(list(Path(temp).iterdir()),[])
 def test_all_tied(self):
  scores=np.ones((2,5,5)); masks=np.zeros_like(scores,bool); masks[1,1:3,1:3]=True
  with tempfile.TemporaryDirectory() as temp:
   result=pixel_metrics(lambda:iter(zip(scores,masks)),temp,7)
  self.assertAlmostEqual(result['pixel_auroc'],.5)
  self.assertAlmostEqual(result['pixel_aupro_030'],.15)

if __name__=='__main__': unittest.main()
