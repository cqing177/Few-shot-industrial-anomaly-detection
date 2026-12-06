"""Frozen Part 3 protocol: 448 vs 672 vs equal-weight aligned feature fusion.

Run a single complete pilot, then extend the SAME contract with --resume.
No hyperparameters are chosen from pilot/test outcomes.
"""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import faiss
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_curve

from multiscale import ROOT, VARIANTS, ScaleExtractor, pack_memory_bank
from validate_multiscale import SOURCE, DATA, digest, read_json, read_csv, write_csv, validate_sources, CATEGORIES
sys.path.insert(0,str(ROOT/'part1'))
sys.path.insert(0,str(ROOT/'part2'))
sys.path.insert(0,str(ROOT/'tools'))
from experiment import atomic_json, identity, seal_run, verified_complete
from protocol import check_protocol, verify_data
from gpu_part2_metrics import evaluate_saved
from src.utils import augment_image, get_dataset_info, limit_cpu_threads, dists2map, list_images
from src.post_eval import mean_top1p

TOL=1e-6
METRICS=['image_auroc','pixel_auroc','pixel_aupro_030','image_ap','image_f1_max',
         'pixel_f1_max','fpr_calibrated','fnr_calibrated','tiny_recall','small_recall','larger_recall',
         'fnr_at_fpr05_test_roc','mean_inference_ms','memory_bank_mib','peak_gpu_memory_mb']


def image(name):
    im=cv2.imread(str(DATA/name),cv2.IMREAD_COLOR)
    if im is None: raise FileNotFoundError(name)
    return cv2.cvtColor(im,cv2.COLOR_BGR2RGB)


def predict(extractor,index,name,variant,masking):
    torch.cuda.synchronize();start=time.perf_counter()
    im=image(name)
    f,raw,grid,geometry=extractor.extract(im,variant)
    keep=extractor.mask(raw,grid,variant,masking)
    if not keep.any(): raise ValueError('Empty foreground mask: '+name)
    query=np.ascontiguousarray(f[keep],dtype=np.float32)
    faiss.normalize_L2(query)
    d=index.search(query,1)[0][:,0]/2
    patch=np.zeros(len(f),dtype=float);patch[keep]=d;patch=patch.reshape(grid)
    score=float(mean_top1p(patch.ravel()))
    native=dists2map(patch,im.shape)
    torch.cuda.synchronize();seconds=time.perf_counter()-start
    assert np.isfinite(patch).all() and np.isfinite(native).all() and np.isfinite(score)
    return dict(file=name,score=score,seconds=seconds,original_height=im.shape[0],original_width=im.shape[1],
                grid_height=grid[0],grid_width=grid[1],foreground_patches=int(keep.sum()),total_patches=int(keep.size),
                mask_sha256=hashlib.sha256(keep.tobytes()).hexdigest(),
                border_replication_fraction=geometry['border_replication_fraction'],
                outside_low_crop_fraction=geometry['outside_low_crop_fraction']),patch,keep


def source_run(category,shots,seed,manifest,source_id):
    folder=SOURCE/category/f'{shots}shot_seed{seed}'
    stamp=read_json(folder/'complete.json')
    assert stamp['contract_id']==source_id
    for name in ['manifest.json','predictions.csv','calibration.csv','config.json','metrics.json']:
        assert digest(folder/name)==stamp['artifacts'][name],str(folder/name)
    assert read_json(folder/'manifest.json')==manifest
    return folder,stamp


def infer(extractor,folder,spec,variant,contract,masking,rotation):
    category,shots,seed=spec['category'],spec['shots'],spec['seed']
    manifest=spec['manifest']
    source,stamp=source_run(category,shots,seed,manifest,contract['source_contract'])
    old_cal={r['file']:float(r['score']) for r in read_csv(source/'calibration.csv')}
    old_predictions={r['file']:r for r in read_csv(source/'predictions.csv')}
    folder.mkdir(parents=True,exist_ok=True);(folder/'maps').mkdir(exist_ok=True)
    atomic_json(folder/'manifest.json',manifest)
    np.random.seed(seed);torch.manual_seed(seed);torch.cuda.empty_cache()
    torch.cuda.synchronize();start=time.perf_counter()
    features=[]
    for name in manifest['references']:
        im=image(name)
        for a in augment_image(im) if rotation else [im]:
            f,_,_,_=extractor.extract(a,variant);features.append(f)
    bank=pack_memory_bank(features);del features
    faiss.normalize_L2(bank)
    index=faiss.IndexFlatL2(bank.shape[1]);index.add(bank)
    bank_bytes=bank.nbytes;del bank
    torch.cuda.synchronize();setup=time.perf_counter()-start
    test_rng=np.random.get_state()
    calibration=[];cal_patches=[];max_cal_error=0.
    for name in manifest['calibration']:
        row,patch,_=predict(extractor,index,name,variant,masking)
        calibration.append(row);cal_patches.append(patch.ravel())
        if variant=='single448':
            max_cal_error=max(max_cal_error,abs(row['score']-old_cal[name]))
            assert max_cal_error<=TOL,('448 calibration mismatch',name,max_cal_error)
    threshold=float(np.percentile([r['score'] for r in calibration],95))
    display=float(np.percentile(np.concatenate(cal_patches),99));del cal_patches
    if variant=='single448': assert abs(threshold-read_json(source/'config.json')['threshold'])<=TOL
    write_csv(folder/'calibration.csv',calibration)
    atomic_json(folder/'config.json',dict(variant=variant,threshold=threshold,pixel_display_threshold=display,
        source_manifest_sha256=digest(source/'manifest.json'),contract_id=contract['id']))
    np.random.set_state(test_rng)
    warm=image(manifest['references'][0])
    for _ in range(5): extractor.extract(warm,variant)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    rows=[];max_score_error=0.;max_map_error=0.
    for group in ['bad','good']:
        names=list_images(DATA/category/'test'/group)
        for number,filename in enumerate(names,1):
            name=f'{category}/test/{group}/{filename}'
            row,patch,keep=predict(extractor,index,name,variant,masking)
            if variant=='single448':
                old=old_predictions[name]
                assert digest(source/old['map'])==stamp['artifacts'][old['map']]
                with np.load(source/old['map']) as z: error=float(np.max(np.abs(patch-z['patch_distances'])))
                max_map_error=max(max_map_error,error);max_score_error=max(max_score_error,abs(row['score']-float(old['score'])))
                assert max_map_error<=TOL and max_score_error<=TOL,('448 test reproduction mismatch',name,max_map_error)
                assert int(old['foreground_patches'])==row['foreground_patches']
            mapname=f'maps/{group}_{Path(filename).stem}.npz'
            np.savez_compressed(folder/mapname,patch_distances=patch,keep=keep.reshape(patch.shape))
            row.update(label=int(group=='bad'),map=mapname,
                mask=f'{category}/ground_truth/bad/{Path(filename).stem}.png' if group=='bad' else '',
                threshold=threshold,decision='NG' if row['score']>threshold else 'OK')
            rows.append(row)
            if number%25==0 or number==len(names): print(f'  {variant} {category} {shots}shot seed{seed} {group}: {number}/{len(names)}',flush=True)
    by_file={r['file']:r for r in rows}
    assert set(by_file)==set(old_predictions)
    # Evaluator order matches Part 2 (good then bad), independent of PCA order.
    rows=[by_file[n] for n in old_predictions]
    assert [(r['file'],r['label']) for r in rows]==[(n,int(r['label'])) for n,r in old_predictions.items()]
    write_csv(folder/'predictions.csv',rows)
    stats=dict(category=category,shots=shots,seed=seed,variant=variant,test_images=len(rows),threshold=threshold,
        memory_bank_mib=bank_bytes/1024**2,memory_bank_patches=int(index.ntotal),memory_bank_setup_seconds=setup,
        mean_inference_ms=float(np.mean([r['seconds'] for r in rows])*1000),
        peak_gpu_memory_mb=torch.cuda.max_memory_allocated()/1024**2,
        peak_gpu_reserved_mb=torch.cuda.max_memory_reserved()/1024**2,
        baseline_calibration_error=max_cal_error if variant=='single448' else None,
        baseline_test_score_error=max_score_error if variant=='single448' else None,
        baseline_test_map_error=max_map_error if variant=='single448' else None)
    atomic_json(folder/'inference_metrics.json',stats)
    files=[p for p in folder.rglob('*') if p.is_file() and (p.suffix=='.npz' or p.name in
        ['manifest.json','config.json','calibration.csv','predictions.csv','inference_metrics.json'])]
    atomic_json(folder/'inference_complete.json',dict(contract_id=contract['id'],
        artifacts={p.relative_to(folder).as_posix():digest(p) for p in files}))


def verify_inference(folder,contract_id):
    p=folder/'inference_complete.json'
    if not p.exists(): return False
    stamp=read_json(p);assert stamp['contract_id']==contract_id
    for name,expected in stamp['artifacts'].items():
        assert digest(folder/name)==expected,('Modified inference artifact',name)
    return True


def decision_metrics(rows):
    normal=[r for r in rows if int(r['label'])==0];bad=[r for r in rows if int(r['label'])==1]
    result=dict(fpr_calibrated=sum(r['decision']=='NG' for r in normal)/len(normal),
                fnr_calibrated=sum(r['decision']=='OK' for r in bad)/len(bad))
    groups={'tiny':[],'small':[],'larger':[]}
    areas=[]
    for r in bad:
        with Image.open(DATA/r['mask']) as im: mask=np.asarray(im.convert('L'))>0
        assert mask.any(),('Empty abnormal ground truth',r['file'])
        ratio=float(mask.mean()); group='tiny' if ratio<=.001 else 'small' if ratio<=.01 else 'larger'
        groups[group].append(r)
        areas.append(dict(file=r['file'],area_ratio=ratio,area_group=group,decision=r['decision']))
    for group,rr in groups.items():
        result[group+'_n']=len(rr)
        result[group+'_recall']=sum(r['decision']=='NG' for r in rr)/len(rr) if rr else None
    fpr,tpr,_=roc_curve([int(r['label']) for r in rows],[float(r['score']) for r in rows])
    result['fnr_at_fpr05_test_roc']=float(1-max(tpr[fpr<=.05]))
    return result,areas


def compare_masks(output,variant,category,shots,seed,folder):
    if variant=='single448': return 'not_applicable'
    other='single672' if variant=='fused448_672' else 'fused448_672'
    peer=output/other/category/f'{shots}shot_seed{seed}'
    if not (peer/'inference_complete.json').exists(): return 'pending_peer'
    assert verify_inference(peer,read_json(folder/'inference_complete.json')['contract_id'])
    for filename in ['calibration.csv','predictions.csv']:
        a={r['file']:r['mask_sha256'] for r in read_csv(folder/filename)}
        b={r['file']:r['mask_sha256'] for r in read_csv(peer/filename)}
        assert a==b,('High-scale/fused PCA mismatch',category,shots,seed)
    return 'PASS'


def summarize(output,contract_id):
    rows=[]
    for p in sorted(output.glob('*/*/*/metrics.json')):
        stamp_path=p.parent/'complete.json'
        if not stamp_path.exists(): continue
        stamp=read_json(stamp_path)
        assert stamp['contract_id']==contract_id and digest(p)==stamp['artifacts']['metrics.json']
        rows.append(read_json(p))
    if not rows: return
    write_csv(output/'per_run.csv',rows)
    summaries=[]
    for v in VARIANTS:
        for c in CATEGORIES+['six_category_macro']:
            for shot in [1,2,4,8]:
                subset=[r for r in rows if r['variant']==v and r['shots']==shot and (r['category']==c or c=='six_category_macro')]
                complete_seeds=[]
                for s in range(3):
                    rr=[r for r in subset if r['seed']==s]
                    if len(rr)==(6 if c=='six_category_macro' else 1): complete_seeds.append(rr)
                item=dict(variant=v,category=c,shots=shot,seeds_completed=len(complete_seeds),status='complete' if len(complete_seeds)==3 else 'incomplete')
                for metric in METRICS:
                    values=[float(np.mean([r[metric] for r in rr])) for rr in complete_seeds if all(r[metric] is not None for r in rr)]
                    item[metric+'_mean']=float(np.mean(values)) if len(values)==3 else ''
                    item[metric+'_std_population']=float(np.std(values)) if len(values)==3 else ''
                summaries.append(item)
    write_csv(output/'summary.csv',summaries)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--categories',nargs='+',choices=CATEGORIES,default=CATEGORIES)
    p.add_argument('--shots',nargs='+',type=int,choices=[1,2,4,8],default=[1,2,4,8])
    p.add_argument('--seeds',nargs='+',type=int,choices=[0,1,2],default=[0,1,2])
    p.add_argument('--variants',nargs='+',choices=VARIANTS,default=list(VARIANTS))
    p.add_argument('--output',type=Path,default=ROOT/'results/part3_multiscale_v1')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args();output=args.output.resolve()
    for key in ['categories','shots','seeds','variants']:
        if len(set(getattr(args,key)))!=len(getattr(args,key)): p.error('Duplicate '+key)
    if output.parent!=(ROOT/'results').resolve() or not output.name.startswith('part3_multiscale_'): p.error('Use results/part3_multiscale_*')
    validation=ROOT/'results/part3_scale_validation_v2'
    assert read_json(validation/'validation.json')['status']=='PASS'
    smoke=read_json(validation/'protocol.json')
    for name,expected in smoke['script_sha256'].items(): assert digest(ROOT/'part3'/name)==expected,('Changed validated code',name)
    print('Checking source protocol, weights and data fingerprints...',flush=True)
    source_contract,_=validate_sources(args.categories)
    baseline=ROOT/'results/part1_gpu'
    protocol=check_protocol(DATA,baseline);verify_data(DATA,baseline)
    if cv2.__version__!='4.11.0' or not torch.cuda.is_available(): raise RuntimeError('Use the existing CUDA .venv-part2 environment')
    assert digest(ROOT/'tools/gpu_part2_metrics.py')==source_contract['configuration']['code_sha256']['tools/gpu_part2_metrics.py']
    torch.cuda.set_device('cuda:0');torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.allow_tf32=False;limit_cpu_threads(2)
    code=['part3/multiscale.py','part3/validate_multiscale.py','part3/evaluate_multiscale.py','part2/protocol.py','part1/experiment.py','tools/gpu_part2_metrics.py']
    contract=dict(schema=1,source_contract=source_contract['id'],validated_protocol_sha256=digest(validation/'protocol.json'),
        validated_result_sha256=digest(validation/'validation.json'),code_sha256={n:digest(ROOT/n) for n in code},
        gpu=torch.cuda.get_device_name(),python=platform.python_version(),
        libraries={n:importlib.metadata.version(n) for n in ['torch','torchvision','numpy','Pillow','scipy','opencv-python','faiss-cpu','scikit-learn']},
        settings='Fixed validated feature/mask/score/calibration settings; 448/672/equal fusion; no feature cache; CPU FAISS; 2 threads',
        evaluation='Unchanged Part 2 GPU full-resolution float64 pixel evaluator; AUPRO FPR cap .30; test-swept F1 separate from calibrated decisions',
        area_bins={'tiny_max':.001,'small_max':.01},roc_point='Descriptive test ROC: best TPR with FPR <= .05; no interpolation; not a deployable calibration guarantee',
        timing='Synchronized decode to native smoothed map, excludes output saving, calibration, bank setup, five reference warmups and evaluation',
        scope='6 classes x 4 shot counts x 3 reference selections x 3 variants; subset CLI only controls scheduling')
    contract['id']=identity(contract)
    output.mkdir(parents=True,exist_ok=True)
    cp=output/'experiment.json'
    if cp.exists():
        assert read_json(cp)==contract,'Experiment contract changed. Preserve output and use a new directory.'
        if not args.resume: p.error('Existing output requires --resume')
    else:
        if any(output.iterdir()): p.error('Output contains unknown files')
        atomic_json(cp,contract)
    extractor=None
    _,_,masking,rotation=get_dataset_info('VisA','agnostic')
    for spec in protocol['runs']:
        c,s,k=spec['category'],spec['seed'],spec['shots']
        if c not in args.categories or s not in args.seeds or k not in args.shots: continue
        for v in args.variants:
            folder=output/v/c/f'{k}shot_seed{s}'
            if verified_complete(folder,contract['id']):
                compare_masks(output,v,c,k,s,folder)
                print('SKIP verified '+str(folder),flush=True);continue
            if not verify_inference(folder,contract['id']):
                if extractor is None: extractor=ScaleExtractor()
                infer(extractor,folder,spec,v,contract,masking[c],rotation[c])
            rows=read_csv(folder/'predictions.csv')
            for row in rows:
                for key in ['label','original_height','original_width']: row[key]=int(row[key])
            mask_check=compare_masks(output,v,c,k,s,folder)
            print('Evaluating '+str(folder),flush=True)
            result=read_json(folder/'inference_metrics.json')
            result.update(evaluate_saved(DATA,folder,rows,c,s))
            result['peak_gpu_memory_including_evaluation_mb']=torch.cuda.max_memory_allocated()/1024**2
            decisions,areas=decision_metrics(rows);result.update(decisions)
            result['high_vs_fused_mask_check']=mask_check
            if v=='single448':
                old=read_json(SOURCE/c/f'{k}shot_seed{s}'/'metrics.json')
                for metric in ['image_auroc','pixel_auroc','pixel_aupro_030']:
                    assert abs(result[metric]-old[metric])<=1e-7,('Baseline metric mismatch',metric)
            atomic_json(folder/'metrics.json',result);write_csv(folder/'area_groups.csv',areas)
            seal_run(folder,contract['id']);summarize(output,contract['id'])
            print(f"COMPLETE {v} {c} {k}shot seed{s}: image AUROC={result['image_auroc']:.5f}, pixel AUROC={result['pixel_auroc']:.5f}, FPR={result['fpr_calibrated']:.3f}, tiny recall={result['tiny_recall']}",flush=True)
    summarize(output,contract['id'])
    print('REQUESTED RUNS COMPLETE: '+str(output/'per_run.csv'),flush=True)


if __name__=='__main__': main()
