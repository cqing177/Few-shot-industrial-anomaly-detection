"""Reevaluate sealed Part 1 predictions with the same GPU metrics as Part 2."""
import argparse,csv,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'part1'))
sys.path.insert(0,str(ROOT/'part2'))
from experiment import atomic_json,identity,seal_run,verified_complete
from protocol import CATEGORIES,SHOTS,SEEDS,digest,read_json,check_protocol,verify_data
from official_evaluation import summary_rows
from gpu_part2_metrics import pixel_metrics,image_metrics
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def native_pairs(data,folder,rows,device):
    for index,row in enumerate(rows,1):
        with Image.open(data/row['file']) as im: w,h=im.size
        with np.load(folder/row['map']) as archive: amap=archive['anomaly_map']
        # Preserve original Part 1 float32 interpolation BEFORE metric conversion.
        if amap.dtype!=np.float32: raise ValueError('Expected original Part 1 float32 map')
        native=F.interpolate(torch.as_tensor(amap,device=device)[None,None],size=(h,w),mode='bilinear',align_corners=False)[0,0]
        if int(row['label']):
            with Image.open(data/row['file'].split('/')[0]/'ground_truth/bad'/f'{Path(row["file"]).stem}.png') as im:
                mask=np.asarray(im.convert('L'))>0
        else: mask=np.zeros((h,w),bool)
        if index%20==0: print(f'Pixel pass: {index}/{len(rows)} images',flush=True)
        yield native,mask


def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--categories',nargs='+',choices=CATEGORIES,default=['candle'])
    parser.add_argument('--shots',nargs='+',type=int,choices=SHOTS,default=[1])
    parser.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=[0])
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    source=ROOT/'results/part1_gpu'; output=ROOT/'results/part1_reevaluated';data=ROOT/'data/VisA_pytorch/1cls'
    print('Checking original Part 1 protocol and dataset...',flush=True)
    protocol=check_protocol(data,source);verify_data(data,source)
    contract=dict(source_contract_id=protocol['baseline_contract_id'],
       evaluator_sha256=digest(ROOT/'tools/gpu_part2_metrics.py'),runner_sha256=digest(Path(__file__)),
       summary_sha256=digest(ROOT/'part2/official_evaluation.py'),
       torch=torch.__version__,numpy=np.__version__,device=torch.cuda.get_device_name(0),
       interpolation='original float32 bilinear align_corners=False; then float64 metrics',
       image_score='original predictions.csv score; never DINOv2 aggregation',
       efficiency='copied from sealed original inference; reevaluation recorded separately')
    contract['id']=identity(contract)
    if not args.check_only:
        output.mkdir(exist_ok=True)
        if (output/'experiment.json').exists() and read_json(output/'experiment.json')!=contract:
            raise ValueError('Reevaluation contract changed; preserve existing results and use a reviewed migration')
        atomic_json(output/'experiment.json',contract)
    for spec in protocol['runs']:
        c,k,s=spec['category'],spec['shots'],spec['seed']
        if c not in args.categories or k not in args.shots or s not in args.seeds: continue
        folder=source/c/f'{k}shot_seed{s}'; target=output/c/f'{k}shot_seed{s}'
        if not verified_complete(folder,contract['source_contract_id']):raise ValueError('Source not complete')
        if args.check_only:
            print(f'PASS source artifacts: {c}/{k}shot_seed{s}',flush=True);continue
        if verified_complete(target,contract['id']):
            if args.resume: print(f'Skip complete: {target}',flush=True);continue
            raise ValueError('Output complete; use --resume')
        with (folder/'predictions.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
        if [(r['file'],int(r['label'])) for r in rows]!=[(f,int(y)) for f,y in protocol['test_lists'][c]]:raise ValueError('Test list mismatch')
        original=read_json(folder/'metrics.json')
        print(f'Reevaluating {c}/{k}shot_seed{s}; no inference...',flush=True)
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
        evaluated=pixel_metrics(lambda:native_pairs(data,folder,rows,'cuda:0'))
        evaluated.update(image_metrics([int(r['label']) for r in rows],[float(r['score']) for r in rows]))
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        result={key:value for key,value in original.items() if key not in {'image_auroc','image_ap','pixel_auroc','pixel_ap','pixel_aupro_030','contract_id'}}
        result.update(evaluated,contract_id=contract['id'],source_contract_id=contract['source_contract_id'],
                      reevaluation_seconds=elapsed,reevaluation_peak_gpu_allocated_mib=torch.cuda.max_memory_allocated()/1024**2)
        target.mkdir(parents=True,exist_ok=True)
        atomic_json(target/'source.json',dict(folder=str(folder),complete_sha256=digest(folder/'complete.json'),
                    efficiency_origin='original sealed metrics.json', original_common_metrics={key:original[key] for key in evaluated if key in original},
                    differences={key:evaluated[key]-original[key] for key in evaluated if key in original}))
        atomic_json(target/'metrics.json',result);seal_run(target,contract['id'])
        allrows=[read_json(p) for p in sorted(output.glob('*/*/metrics.json')) if verified_complete(p.parent,contract['id'])]
        write_csv(output/'per_run.csv',allrows);write_csv(output/'summary.csv',summary_rows(allrows,CATEGORIES))
        print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
