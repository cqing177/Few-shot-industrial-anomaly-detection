import sys,csv,json
from pathlib import Path
sys.path.insert(0,'demo')
import app as demo
import torch
from src.utils import limit_cpu_threads
limit_cpu_threads(2);torch.manual_seed(0);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cudnn.allow_tf32=False
report=[]
for file in demo.PRESETS:
 category=file.split('/')[0];raw=(demo.DATA/file).read_bytes()
 for method,folder in [('part1','part1_gpu'),('part2','part2_gpu_eval')]:
  result=demo.predict(raw,category,method)
  with (demo.ROOT/'results'/folder/category/'1shot_seed0/predictions.csv').open(encoding='utf-8-sig') as f:old=next(r for r in csv.DictReader(f) if r['file']==file)
  item=dict(file=file,method=method,score=result['score'],recorded=float(old['score']),difference=result['score']-float(old['score']),decision=result['decision'],recorded_decision=old['decision'])
  report.append(item);print(json.dumps(item),flush=True)
Path('demo/validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
client=demo.app.test_client()
assert client.get('/').status_code==200
assert client.post('/predict',data={'category':'invalid'}).status_code==400
assert client.post('/predict',data={'category':'candle','method':'part1','preset':demo.PRESETS[0]}).status_code==200
print('HTTP checks PASS',flush=True)
