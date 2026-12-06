"""Normal-only implementation/resource validation. Never opens test images/GT.

This is a 1-shot, seed-0 smoke experiment, NOT final detection evaluation.
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import cv2
import faiss
import numpy as np
import torch

from multiscale import ROOT, VARIANTS, ScaleExtractor, pack_memory_bank
from src.utils import augment_image, get_dataset_info, limit_cpu_threads, dists2map
from src.post_eval import mean_top1p

CATEGORIES=['candle','capsules','cashew','chewinggum','fryum','pipe_fryum']
SOURCE=ROOT/'results/part2_gpu_eval'
DATA=ROOT/'data/VisA_pytorch/1cls'
TOL=1e-6


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()


def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))


def write_csv(path,rows):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def load_normal(name):
    if '/train/good/' not in name:
        raise ValueError('This validation is restricted to normal training images')
    im=cv2.imread(str(DATA/name),cv2.IMREAD_COLOR)
    if im is None: raise FileNotFoundError(name)
    return cv2.cvtColor(im,cv2.COLOR_BGR2RGB)


def validate_sources(categories):
    contract=read_json(SOURCE/'experiment.json')
    unhashed={k:v for k,v in contract.items() if k!='id'}
    assert hashlib.sha256(json.dumps(unhashed,sort_keys=True).encode()).hexdigest()==contract['id']
    config=contract['configuration']; mp=config['model_provenance']
    for name in ['backbones','utils','post_eval']:
        key=f'external/AnomalyDINO-main/src/{name}.py'
        assert digest(ROOT/key)==config['code_sha256'][key], key
    assert digest(mp['checkpoint'])==mp['checkpoint_sha256']
    for name,expected in mp['source_sha256'].items():
        assert digest(Path(mp['torch_hub_source'])/name)==expected, name
    expected_data={r['file']:r['sha256'] for r in contract['data_files']}
    sources={}
    for category in categories:
        folder=SOURCE/category/'1shot_seed0'
        stamp=read_json(folder/'complete.json')
        assert stamp['contract_id']==contract['id']
        for name in ['manifest.json','calibration.csv','config.json']:
            assert digest(folder/name)==stamp['artifacts'][name],name
        manifest=read_json(folder/'manifest.json')
        assert manifest['shots']==1 and manifest['seed']==0 and manifest['short_edge']==448
        assert len(manifest['references'])==1 and len(manifest['calibration'])==20
        assert not set(manifest['references'])&set(manifest['calibration'])
        for name in manifest['references']+manifest['calibration']:
            assert '/train/good/' in name and digest(DATA/name)==expected_data[name],name
        baseline=read_csv(folder/'calibration.csv')
        assert [r['file'] for r in baseline]==manifest['calibration']
        sources[category]=(manifest,{r['file']:float(r['score']) for r in baseline},read_json(folder/'config.json'))
    return contract,sources


def run_variant(extractor,category,variant,source,output,masking,rotation):
    manifest,old_scores,old_config=source
    folder=output/category/variant;folder.mkdir(parents=True)
    torch.cuda.empty_cache()
    np.random.seed(0);torch.manual_seed(0)
    warm=load_normal(manifest['references'][0])
    for _ in range(5): extractor.extract(warm,variant)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    parts=[]
    for name in manifest['references']:
        image=load_normal(name)
        for a in augment_image(image) if rotation else [image]:
            f,_,_,_=extractor.extract(a,variant)
            parts.append(f)
    bank=pack_memory_bank(parts);del parts
    faiss.normalize_L2(bank)
    index=faiss.IndexFlatL2(bank.shape[1]);index.add(bank)
    bank_bytes=bank.nbytes;del bank
    torch.cuda.synchronize();setup=time.perf_counter()-start
    setup_peak=torch.cuda.max_memory_allocated()/1024**2
    torch.cuda.reset_peak_memory_stats()
    rows=[];masks={};geometries=[]
    for name in manifest['calibration']:
        torch.cuda.synchronize();start=time.perf_counter()
        image=load_normal(name)
        f,raw,grid,geometry=extractor.extract(image,variant)
        keep=extractor.mask(raw,grid,variant,masking)
        if not keep.any(): raise ValueError('Empty foreground mask: '+name)
        query=np.ascontiguousarray(f[keep],dtype=np.float32)
        faiss.normalize_L2(query)
        distances=index.search(query,1)[0][:,0]/2
        patch=np.zeros(len(f),dtype=float);patch[keep]=distances
        score=float(mean_top1p(patch))
        native=dists2map(patch.reshape(grid),image.shape)
        torch.cuda.synchronize();ms=(time.perf_counter()-start)*1000
        assert np.isfinite(patch).all() and np.isfinite(native).all() and np.isfinite(score)
        del native
        if variant=='single448' and abs(score-old_scores[name])>TOL:
            raise AssertionError(f'448 calibration mismatch: {name}, got={score}, expected={old_scores[name]}')
        masks[name]=hashlib.sha256(keep.tobytes()).hexdigest()
        rows.append(dict(file=name,score=score,seconds=ms/1000,grid_height=grid[0],grid_width=grid[1],
                         foreground_patches=int(keep.sum()),total_patches=int(keep.size),
                         border_replication_fraction=geometry['border_replication_fraction'],
                         outside_low_crop_fraction=geometry['outside_low_crop_fraction']))
        geometries.append(dict(file=name,**geometry))
        np.savez_compressed(folder/(Path(name).stem+'.npz'),patch_distances=patch.reshape(grid),keep=keep.reshape(grid))
    threshold=float(np.percentile([r['score'] for r in rows],95))
    error=max(abs(r['score']-old_scores[r['file']]) for r in rows) if variant=='single448' else None
    if variant=='single448': assert abs(threshold-old_config['threshold'])<=TOL
    result=dict(category=category,variant=variant,shots=1,seed=0,calibration_images=20,threshold=threshold,
                mean_normal_inference_ms=float(np.mean([r['seconds'] for r in rows])*1000),
                median_normal_inference_ms=float(np.median([r['seconds'] for r in rows])*1000),
                memory_bank_patches=int(index.ntotal),memory_bank_mib=bank_bytes/1024**2,
                bank_setup_seconds=setup,peak_gpu_allocated_mib=max(setup_peak,torch.cuda.max_memory_allocated()/1024**2),
                peak_gpu_reserved_mib=torch.cuda.max_memory_reserved()/1024**2,
                baseline448_max_score_error=error,
                max_outside_low_crop_fraction=max(r['outside_low_crop_fraction'] for r in rows),
                status='PASS')
    write_csv(folder/'calibration.csv',rows)
    write_json(folder/'geometry.json',geometries)
    write_json(folder/'mask_hashes.json',masks)
    write_json(folder/'result.json',result)
    print(f"PASS {category:12} {variant:14} | {result['mean_normal_inference_ms']:.1f} ms | bank {result['memory_bank_mib']:.2f} MiB | GPU allocated {result['peak_gpu_allocated_mib']:.1f} MiB",flush=True)
    return result,masks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--categories',nargs='+',choices=CATEGORIES,default=CATEGORIES)
    p.add_argument('--output',type=Path,default=ROOT/'results/part3_scale_validation_v1')
    args=p.parse_args()
    if len(set(args.categories))!=len(args.categories): p.error('Duplicate categories')
    output=args.output.resolve()
    if output.parent!=(ROOT/'results').resolve() or not output.name.startswith('part3_scale_validation'):
        p.error('Use a dedicated results/part3_scale_validation* directory')
    if output.exists() and any(output.iterdir()):
        p.error('Output is not empty. Preserve it and specify a new --output, e.g. results/part3_scale_validation_v2')
    print('Checking original code, model and NORMAL data hashes...',flush=True)
    contract,sources=validate_sources(args.categories)
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/'protocol.json',dict(source_contract=contract['id'],categories=args.categories,shots=1,seed=0,
        variants=list(VARIANTS),fusion='Align raw 448 to 672 grid; L2-normalize each branch, equal average, then L2-normalize',
        alignment='Original-coordinate patch centers, bilinear, align_corners=False, border replication',
        masking='A0 uses raw 448; A1 and A2 use raw 672 with identical PCA RNG; reference masking off',
        scoring='Original mean_top1p over full masked grid; original normalized FAISS L2/2',
        calibration='Original 20 normal images; 95th percentile, independently per variant',
        timing='Synchronized decode through native map smoothing; excludes saving, bank construction and five reference warmups; no feature caching',
        limitations='Normal-only 1-shot seed-0 smoke. No test AUROC/FPR/recall; no 8-shot memory guarantee. CPU bank MiB is vector payload, not full process RAM.',
        script_sha256={name:digest(ROOT/'part3'/name) for name in ['multiscale.py','validate_multiscale.py','test_multiscale.py']},
        references_and_calibration={c:sources[c][0] for c in args.categories}))
    if cv2.__version__!='4.11.0': raise RuntimeError('Use the existing .venv-part2 environment (OpenCV 4.11.0)')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is required for this validation')
    torch.cuda.set_device('cuda:0')
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    limit_cpu_threads(2)
    extractor=ScaleExtractor()
    _,_,masking,rotation=get_dataset_info('VisA','agnostic')
    results=[]; mask_checks=[]
    for category in args.categories:
        pair={}
        for variant in VARIANTS:
            result,masks=run_variant(extractor,category,variant,sources[category],output,masking[category],rotation[category])
            results.append(result);pair[variant]=masks
            write_csv(output/'summary.csv',results)
        assert pair['single672']==pair['fused448_672'], '672 vs fused PCA masks differ: '+category
        mask_checks.append(dict(category=category,identical_masks=20,status='PASS'))
    write_json(output/'validation.json',dict(status='PASS',completed_runs=len(results),test_images_read=0,
        baseline448_reproduced=True,high_vs_fused_mask_checks=mask_checks,gpu=torch.cuda.get_device_name(),
        next_step='Review resources and geometry before implementing the full test evaluation runner.'))
    print('COMPLETE: '+str(output/'validation.json'),flush=True)


if __name__=='__main__': main()
