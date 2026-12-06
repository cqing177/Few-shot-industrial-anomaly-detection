"""Configuration/data fingerprints and verified completion records."""
import hashlib
import json
from pathlib import Path
import platform
import importlib.metadata
import numpy as np

METRICS = ['image_auroc', 'image_ap', 'pixel_auroc', 'pixel_ap', 'pixel_aupro_030',
           'mean_inference_ms', 'peak_gpu_memory_mb']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def ensure_contract(output, root, categories, size, device, gpu_name):
    output.mkdir(parents=True, exist_ok=True)
    code = Path(__file__).parent
    configuration = {
        'schema': 3, 'alignment': __import__('alignment').ECC_SETTINGS, 'short_edge': size, 'device': device, 'gpu_name': gpu_name,
        'spatial_preprocess': 'PIL bicubic short-edge resize, crop bottom/right to multiple of 14',
        'rgb': 'float32 / 255', 'sigma': 2.0, 'kernel_size': 17,
        'padding': 'reflect', 'top_fraction': 0.01, 'calibration_count': 20,
        'image_quantile': 0.95, 'display_quantile': 0.99, 'warmup_iterations': 5,
        'aupro_fpr_limit': 0.30, 'region_connectivity': 8, 'std_ddof': 0,
        'code_sha256': {name: digest(code/name) for name in ['baseline.py','baseline_ecc.py','alignment.py','gpu_metrics.py','experiment.py','experiment_ecc.py']},
        'python': platform.python_version(),
        'libraries': {n: importlib.metadata.version(n) for n in ['torch','numpy','Pillow','scipy','opencv-python']}}
    fingerprints = []
    for category in categories:
        base = root/category
        for sub in ['train/good','test/good','test/bad']:
            if not (base/sub).is_dir() or not any((base/sub).iterdir()):
                raise ValueError(f'Missing/empty data directory: {base/sub}')
        for image in (base/'test/bad').iterdir():
            if image.suffix.lower() in {'.jpg','.jpeg','.png'} and not (base/'ground_truth/bad'/f'{image.stem}.png').is_file():
                raise ValueError(f'Missing mask for {image}')
        for path in sorted(base.rglob('*')):
            if path.is_file():
                fingerprints.append({'file':path.relative_to(root).as_posix(), 'bytes':path.stat().st_size, 'sha256':digest(path)})
    contract = {'configuration': configuration, 'data_files': fingerprints}
    contract['id'] = identity(contract)
    path = output/'experiment.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != contract:
            raise ValueError('Code/configuration/device/data changed. Choose a NEW --output directory; old results are preserved.')
    else:
        if any(output.glob('*/*/metrics.json')):
            raise ValueError('Legacy results without fingerprint: choose a new --output directory.')
        atomic_json(path, contract)
    return contract['id']


def seal_run(folder, contract_id):
    artifacts = {p.relative_to(folder).as_posix(): digest(p) for p in sorted(folder.rglob('*'))
                 if p.is_file() and p.name != 'complete.json' and not p.name.endswith('.tmp') and p.name != 'demo.png'}
    atomic_json(folder/'complete.json', {'contract_id': contract_id, 'artifacts': artifacts})


def verified_complete(folder, contract_id):
    stamp = folder/'complete.json'
    if not stamp.exists():
        return False
    record = json.loads(stamp.read_text(encoding='utf-8'))
    if record['contract_id'] != contract_id:
        raise ValueError(f'Run fingerprint mismatch: {folder}')
    for name, expected in record['artifacts'].items():
        path = folder/name
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f'Completed artifact missing/modified: {path}. Use a new output directory.')
    return True


def summary_rows(rows, categories):
    keys = [(r['category'],r['shots'],r['seed']) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate experiment records')
    result = []
    for category in categories+['six_category_macro']:
        for shots in [1,2,4,8]:
            seed_values = []
            for seed in [0,1,2]:
                subset = [r for r in rows if r['shots']==shots and r['seed']==seed and
                          (r['category'] in categories if category=='six_category_macro' else r['category']==category)]
                if len(subset)==(len(categories) if category=='six_category_macro' else 1):
                    seed_values.append([np.mean([r[k] for r in subset]) for k in METRICS])
            complete = len(seed_values)==3
            item = {'category':category,'shots':shots,'status':'complete' if complete else 'incomplete',
                    'seeds_completed':len(seed_values),'seeds_required':3}
            for i, key in enumerate(METRICS):
                item[key+'_mean'] = float(np.mean(np.array(seed_values)[:,i])) if complete else ''
                item[key+'_std_population'] = float(np.std(np.array(seed_values)[:,i],ddof=0)) if complete else ''
            result.append(item)
    return result
