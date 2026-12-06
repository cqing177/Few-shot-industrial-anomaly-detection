"""Validate GPU metrics against the completed external-sort result, without inference."""
import sys,json,csv,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'external/AnomalyDINO-main'))
sys.path.insert(0,str(ROOT/'part2'))
from protocol import digest,read_json,verify_data
from gpu_part2_metrics import evaluate_saved
import torch

def main():
 source=ROOT/'results/part2_reevaluation/candle/1shot_seed0_external'
 provenance=read_json(source/'reevaluation.json')
 if provenance['status']!='accuracy_evaluation_complete': raise ValueError('External reference is incomplete')
 for name,h in provenance['input_sha256'].items():
  if digest(source/name)!=h: raise ValueError(f'Changed reference input: {name}')
 data=ROOT/'data/VisA_pytorch/1cls'
 verify_data(data,ROOT/'results/part1_gpu')
 with (source/'predictions.csv').open(encoding='utf-8-sig') as stream: rows=list(csv.DictReader(stream))
 for row in rows:
  for key in ['original_height','original_width','grid_height','grid_width']: row[key]=int(row[key])
 print('Verified saved maps and data. Starting GPU accuracy comparison; no model loading.',flush=True)
 torch.cuda.reset_peak_memory_stats()
 start=time.perf_counter()
 result=evaluate_saved(data,source,rows,'candle',0)
 torch.cuda.synchronize()
 elapsed=time.perf_counter()-start
 reference=read_json(source/'accuracy_metrics.json')
 differences={k:result[k]-reference[k] for k in result}
 tolerance={k:1e-7 if k=='pixel_aupro_030' else 1e-10 for k in result}
 passed=all(abs(differences[k])<=tolerance[k] for k in result)
 report=dict(status='PASS' if passed else 'FAIL',metrics=result,differences=differences,tolerance=tolerance,
  evaluation_seconds=elapsed,peak_gpu_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
  source=str(source),reference_metrics_sha256=digest(source/'accuracy_metrics.json'),
  evaluator_sha256=digest(ROOT/'tools/gpu_part2_metrics.py'),input_sha256=provenance['input_sha256'])
 output=ROOT/'results/part2_gpu_validation';output.mkdir(exist_ok=True)
 (output/'candle_1shot_seed0.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 print(json.dumps({k:v for k,v in report.items() if k!='input_sha256'},indent=2),flush=True)
 if not passed: raise ValueError('GPU metrics differ beyond tolerance; do not use for full experiments')

if __name__=='__main__': main()
