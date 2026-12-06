"""File-format bridge to the official evaluator (Windows TIFF path compatibility fix); no model inference."""
import json
import tempfile
from pathlib import Path

import numpy as np

METRICS = ['image_auroc', 'image_ap', 'image_f1_max', 'pixel_auroc',
           'pixel_f1_max', 'pixel_aupro_030', 'mean_inference_ms', 'peak_gpu_memory_mb']


def evaluate_run(data_root, folder, rows, category, seed):
    from src.post_eval import eval_finished_run
    from src.utils import dists2map
    import tifffile
    folder = Path(folder)
    # Temporary files are confined to this run. Original NPZ maps remain sealed.
    with tempfile.TemporaryDirectory(prefix='official_eval_', dir=folder) as temp:
        root = Path(temp)
        for row in rows:
            relative = Path(row['file'])
            if relative.parts[:2] != (category, 'test') or relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Unexpected test image path')
            target = root / relative.with_suffix('')
            target.parent.mkdir(parents=True, exist_ok=True)
            with np.load(folder / row['map']) as archive:
                patches = archive['patch_distances']
            np.save(str(target) + '.npy', patches)
            native = dists2map(patches, (row['original_height'], row['original_width'], 3))
            tifffile.imwrite(str(target) + '.tiff', native)
        output = folder / 'official_metrics'
        eval_finished_run(dataset='VisA', dataset_base_dir=str(data_root),
                          anomaly_maps_dir=str(root), output_dir=str(output),
                          seed=seed, pro_integration_limit=0.30, eval_clf=True,
                          eval_segm=True, delete_tiff_files=False,
                          aggregation_statistics='meantop1p', objects=[category])
    raw = json.loads((output / f'metrics_seed={seed}.json').read_text())[category]
    mapping = {'image_auroc': 'classification_AUROC', 'image_ap': 'classification_AP',
               'image_f1_max': 'classification_F1', 'pixel_auroc': 'seg_AUROC',
               'pixel_f1_max': 'seg_F1', 'pixel_aupro_030': 'seg_AUPRO'}
    metrics = {key: float(raw[value]) for key, value in mapping.items()}
    if not all(np.isfinite(value) for value in metrics.values()):
        raise ValueError('Official evaluation produced nonfinite metrics')
    return metrics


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
