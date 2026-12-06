import sys,unittest
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,precision_recall_curve,average_precision_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'external/AnomalyDINO-main'))
from src.post_eval import compute_pro,trapezoid
from gpu_part2_metrics import pixel_metrics,image_metrics

class GpuTests(unittest.TestCase):
 def test_official(self):
  for seed in range(6):
   rng=np.random.default_rng(seed)
   scores=rng.random((3,9,11)) if seed%2 else rng.integers(0,4,(3,9,11)).astype(float)
   if seed==5: scores[:]=1
   masks=np.zeros(scores.shape,bool);masks[1,1:4,1:4]=1;masks[1,6:8,7:9]=1;masks[2,2:6,2:7]=1
   x,y=compute_pro(list(scores),list(masks))
   result=pixel_metrics(lambda:iter(zip(scores,masks)),'cuda:0')
   p,r,_=precision_recall_curve(masks.ravel(),scores.ravel());f=np.divide(2*p*r,p+r,out=np.zeros_like(p),where=p+r!=0).max()
   self.assertAlmostEqual(result['pixel_auroc'],roc_auc_score(masks.ravel(),scores.ravel()),places=12)
   self.assertAlmostEqual(result['pixel_f1_max'],f,places=12)
   self.assertAlmostEqual(result['pixel_aupro_030'],trapezoid(x,y,x_max=.3)/.3,delta=1e-7)
 def test_image(self):
  labels=[0,1,0,1,1];scores=[.1,.2,.2,.8,.8]
  result=image_metrics(labels,scores)
  p,r,_=precision_recall_curve(labels,scores)
  self.assertAlmostEqual(result['image_f1_max'],max(2*p*r/(p+r)),places=12)
  self.assertAlmostEqual(result['image_ap'],average_precision_score(labels,scores),places=12)

if __name__=='__main__': unittest.main()
