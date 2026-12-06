"""Course-project entry point for the official AnomalyDINO implementation.

No project code is executed merely by importing this module. --check-only uses
only the standard library and never loads a model or downloads weights.
"""
import argparse
import csv
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

from protocol import CATEGORIES, SHOTS, SEEDS, check_protocol, digest, read_json, verify_data

PROJECT = Path(__file__).resolve().parents[1]
OFFICIAL = PROJECT / 'external/AnomalyDINO-main'


def write_csv(path, rows):
    if not rows:
        raise ValueError(f'Cannot write an empty results table: {path}')
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=PROJECT / 'data/VisA_pytorch/1cls')
    parser.add_argument('--baseline', type=Path, default=PROJECT / 'results/part1_gpu')
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--eval-backend', choices=['external', 'gpu'], default='external')
    parser.add_argument('--categories', nargs='+', choices=CATEGORIES, default=['candle'])
    parser.add_argument('--shots', nargs='+', type=int, choices=SHOTS, default=[1])
    parser.add_argument('--seeds', nargs='+', type=int, choices=SEEDS, default=[0])
    parser.add_argument('--eval_segm', action='store_true', help='Required for experiments: use official metric definitions with external-sort pixel evaluation.')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--check-only', action='store_true', help='Check all 72 Part 1 source lists; no model or downloads.')
    parser.add_argument('--resume', action='store_true', help='Skip only sealed, unchanged completed runs.')
    args = parser.parse_args()
    if args.output is None:
        args.output = PROJECT / ('results/part2_gpu_eval' if args.eval_backend == 'gpu' else 'results/part2_external_eval')
    if not args.check_only and not args.eval_segm:
        parser.error('Experiments require --eval_segm to include mandatory pixel evaluation.')
    for name in ['data_root', 'baseline', 'output']:
        setattr(args, name, getattr(args, name).resolve())
    results = (PROJECT / 'results').resolve()
    protected = [p.resolve() for p in results.glob('part1*') if p.is_dir()]
    protected.append(args.baseline)
    if args.output == results or not args.output.is_relative_to(results) or any(
            args.output.is_relative_to(p) or p.is_relative_to(args.output) for p in protected):
        parser.error('--output must be a dedicated directory under results/, outside all Part 1 results.')
    for name in ['categories', 'shots', 'seeds']:
        if len(getattr(args, name)) != len(set(getattr(args, name))):
            parser.error(f'Duplicate --{name} values are not allowed.')
    return args


def model_provenance(torch):
    checkpoint = Path(torch.hub.get_dir()) / 'checkpoints/dinov2_vits14_pretrain.pth'
    if not checkpoint.is_file():
        raise ValueError(f'Cannot fingerprint the expected official checkpoint: {checkpoint}')
    package = sys.modules.get('dinov2')
    if package is None or not getattr(package, '__file__', None):
        raise ValueError('Cannot identify the loaded DINOv2 source package.')
    repo = Path(package.__file__).resolve().parent.parent
    return {'checkpoint': str(checkpoint), 'checkpoint_sha256': digest(checkpoint),
            'torch_hub_source': str(repo),
            'source_sha256': {p.relative_to(repo).as_posix(): digest(p) for p in sorted(repo.rglob('*.py'))}}


def ensure_contract(args, protocol, data_files, model_info, torch):
    from experiment import atomic_json, identity
    code_paths = list((PROJECT / 'part2').rglob('*.py')) + list(OFFICIAL.rglob('*.py'))
    code_paths += [PROJECT / 'part1/experiment.py', PROJECT / 'tools/external_pixel_metrics.py', PROJECT / 'tools/gpu_part2_metrics.py']
    packages = ['torch', 'torchvision', 'numpy', 'Pillow', 'scipy', 'opencv-python',
                'scikit-learn', 'faiss-cpu', 'tifffile', 'matplotlib', 'pandas', 'PyYAML', 'tqdm', 'threadpoolctl']
    configuration = {
        'schema': 3, 'model_name': 'dinov2_vits14', 'short_edge': 448, 'layer': 'official default last block',
        'preprocess': 'agnostic', 'rotation_degrees': list(range(0, 360, 45)),
        'mask_query': True, 'mask_ref_images': False, 'knn_metric': 'L2_normalized', 'k_neighbors': 1,
        'faiss_on_cpu': True, 'cpu_threads': 2, 'warmup_iterations': 5,
        'image_score': 'official mean_top1p on masked patch distances; floor(1%); max if floor is zero',
        'pixel_map': 'official dists2map: cv2 INTER_LINEAR to original image size, scipy Gaussian sigma=4',
        'evaluation': 'official metric definitions; full-resolution float64; backend=' + args.eval_backend,
        'eval_backend': args.eval_backend,
        'pixel_metric_dtype': 'official native anomaly-map dtype; no float32 conversion',
        'f1_definition': 'maximum over test thresholds; not the calibrated operating threshold',
        'image_threshold': '95th percentile of 20 normal calibration image scores, linear interpolation',
        'display_threshold': '99th percentile of calibration raw patch distances; visualization only',
        'data_normalization': 'official ImageNet channel normalization; no per-test-image score normalization',
        'calibration_in_memory_bank': False, 'feature_cache': False, 'std_ddof': 0, 'aupro_fpr_limit': 0.30,
        'device': args.device, 'gpu_name': torch.cuda.get_device_name(args.device),
        'python': platform.python_version(), 'libraries': {p: importlib.metadata.version(p) for p in packages},
        'numpy_rng': 'seed equals reference-block seed; reset before each run',
        'calibration_rng': 'NumPy state restored before tests so calibration PCA cannot advance the test random stream',
        'timing': 'CUDA-synchronized wall time including decode/resize/normalize, transfers, frozen backbone, query PCA/mask, CPU FAISS, image scoring and native map resize/smoothing; excludes model load, bank setup, calibration, warmup, callback saving, plotting and evaluation',
        'baseline_contract_id': protocol['baseline_contract_id'], 'model_provenance': model_info,
        'code_sha256': {p.relative_to(PROJECT).as_posix(): digest(p) for p in sorted(code_paths)},
        'manifests': [{k: r[k] for k in ['category', 'shots', 'seed', 'source_manifest_sha256']} for r in protocol['runs']]}
    contract = {'configuration': configuration, 'data_files': data_files}
    contract['id'] = identity(contract)
    path = args.output / 'experiment.json'
    if path.exists():
        if read_json(path) != contract:
            raise ValueError('Code, data, weights, libraries or configuration changed. Use a NEW --output directory.')
    else:
        if any(args.output.glob('*/*/metrics.json')) or any(args.output.glob('*/*/manifest.json')):
            raise ValueError('Untracked previous results found. Use a NEW --output directory.')
        atomic_json(path, contract)
    return contract['id']


def load_native_map(folder, row):
    import numpy as np
    from src.utils import dists2map
    with np.load(folder / row['map']) as archive:
        patches = archive['patch_distances']
    return dists2map(patches, (row['original_height'], row['original_width'], 3))


def save_examples(root, folder, rows, display_threshold):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image
    good = sorted((r for r in rows if r['label'] == 0), key=lambda r: r['score'], reverse=True)
    bad = sorted((r for r in rows if r['label'] == 1), key=lambda r: r['score'])
    selected, seen = [], set()
    for row in good[:2] + bad[:2] + bad[-1:]:
        if row['file'] not in seen:
            selected.append(row)
            seen.add(row['file'])
    examples = folder / 'examples'
    examples.mkdir(exist_ok=True)
    for number, row in enumerate(selected, 1):
        with Image.open(root / row['file']) as source:
            image = np.asarray(source.convert('RGB'))
        if row['label']:
            with Image.open(root / row['mask']) as source:
                mask = np.asarray(source.convert('L')) > 0
        else:
            mask = np.zeros(image.shape[:2], bool)
        amap = load_native_map(folder, row)
        fig, axes = plt.subplots(1, 4, figsize=(14, 4), layout='constrained')
        for ax in axes:
            ax.axis('off')
        axes[0].imshow(image); axes[0].set_title('Input')
        axes[1].imshow(mask, cmap='gray', vmin=0, vmax=1); axes[1].set_title('Ground truth')
        heat = axes[2].imshow(amap, cmap='turbo', vmin=0, vmax=max(display_threshold, 1e-6))
        axes[2].set_title('Anomaly map')
        axes[3].imshow(image)
        axes[3].imshow(amap, cmap='turbo', vmin=0, vmax=max(display_threshold, 1e-6), alpha=0.60)
        axes[3].set_title('Overlay')
        fig.colorbar(heat, ax=axes[2], fraction=0.045)
        fig.suptitle(f'{row["file"]}\nTruth: {"anomaly" if row["label"] else "normal"} | {row["decision"]} | score={row["score"]:.4f} | threshold={row["threshold"]:.4f}')
        fig.savefig(examples / f'{number}_{Path(row["map"]).stem}.png', dpi=130)
        plt.close(fig)
    write_csv(folder / 'selected_examples.csv', selected)


def run_one(args, spec, expected_tests, model, contract_id):
    import numpy as np
    import torch
    from PIL import Image
    from experiment import atomic_json, seal_run
    if args.eval_backend == 'gpu':
        from gpu_part2_metrics import evaluate_saved
    else:
        from external_pixel_metrics import evaluate_saved
    from src.detection import run_anomaly_detection
    from src.utils import get_dataset_info
    category, shots, seed = (spec[k] for k in ['category', 'shots', 'seed'])
    folder = args.output / category / f'{shots}shot_seed{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'complete.json').exists():
        raise ValueError(f'Unexpected existing completion marker: {folder}')
    # Incomplete runs may be regenerated, but unknown stale maps are never evaluated.
    manifest = spec['manifest']
    atomic_json(folder / 'manifest.json', manifest)
    atomic_json(folder / 'source.json', {'baseline': str(args.baseline),
                                       'manifest_sha256': spec['source_manifest_sha256']})
    maps = folder / 'maps'
    maps.mkdir(exist_ok=True)
    calibration, rows, calibration_patches = [], [], []
    _, anomalies, masking, rotation = get_dataset_info('VisA', 'agnostic')
    stats = {}
    np.random.seed(seed)
    torch.manual_seed(seed)

    def receive(**prediction):
        sample = prediction['sample']
        group, filename = sample.split('/')
        patch = prediction['patch_distances']
        amap = prediction['anomaly_map']
        score = prediction['score']
        if not np.isfinite(patch).all() or not np.isfinite(amap).all() or not np.isfinite(score):
            raise ValueError(f'Nonfinite prediction: {sample}')
        if group == 'calibration':
            calibration.append({'file': f'{category}/train/good/{filename}', 'score': score})
            calibration_patches.append(patch.ravel().copy())
            return
        name = f'{group}_{Path(filename).stem}.npz'
        np.savez_compressed(maps / name, patch_distances=patch)
        h, w = prediction['image_shape'][:2]
        rows.append({'file': f'{category}/test/{sample}', 'label': int(group == 'bad'), 'score': score,
                     'seconds': prediction['seconds'], 'map': f'maps/{name}',
                     'mask': f'{category}/ground_truth/bad/{Path(filename).stem}.png' if group == 'bad' else '',
                     'original_height': h, 'original_width': w,
                     'grid_height': prediction['grid_size'][0], 'grid_width': prediction['grid_size'][1],
                     'foreground_patches': prediction['foreground_patches'], 'total_patches': prediction['total_patches']})

    print(f'Running {category}, {shots}-shot, seed={seed}; references={manifest["references"]}', flush=True)
    _, setup_seconds, _ = run_anomaly_detection(
        model, category, data_root=str(args.data_root), n_ref_samples=shots,
        object_anomalies=anomalies, plots_dir=str(folder / 'official'),
        save_examples=False, masking=masking[category], mask_ref_images=False, rotation=rotation[category],
        knn_metric='L2_normalized', knn_neighbors=1, faiss_on_cpu=True, seed=seed,
        save_patch_dists=False, save_tiffs=False,
        reference_filenames=[Path(p).name for p in manifest['references']],
        calibration_filenames=[Path(p).name for p in manifest['calibration']],
        prediction_callback=receive, run_stats=stats, warmup_iters=5, full_pipeline_timing=True)
    if [r['file'] for r in calibration] != manifest['calibration']:
        raise ValueError('Calibration predictions are incomplete or out of order')
    # Official query order is bad then good; Part 1 order is good then bad.
    by_file = {r['file']: r for r in rows}
    if len(by_file) != len(rows) or set(by_file) != {name for name, _ in expected_tests}:
        raise ValueError('Test predictions differ from the exact Part 1 test set')
    rows = [by_file[name] for name, _ in expected_tests]
    if [(r['file'], r['label']) for r in rows] != expected_tests:
        raise ValueError('Test label mismatch')
    threshold = float(np.percentile([r['score'] for r in calibration], 95))
    display_threshold = float(np.percentile(np.concatenate(calibration_patches), 99))
    del calibration_patches
    for row in rows:
        row.update(threshold=threshold, decision='NG' if row['score'] > threshold else 'OK')
    write_csv(folder / 'calibration.csv', calibration)
    write_csv(folder / 'predictions.csv', rows)
    config = {'threshold': threshold, 'pixel_display_threshold': display_threshold,
              'display_rule': 'Fixed color scale from 99th percentile of calibration patch distances; no test-image normalization',
              'method': 'Official AnomalyDINO; dinov2_vits14; 448; agnostic; reference masking OFF',
              'pixel_map': 'dists2map at original resolution, then evaluation using official metric definitions',
              'source_manifest_sha256': spec['source_manifest_sha256']}
    atomic_json(folder / 'config.json', config)

    result = {'category': category, 'shots': shots, 'seed': seed, 'contract_id': contract_id,
              'test_images': len(rows),
              'threshold': threshold, 'mean_inference_ms': float(np.mean([r['seconds'] for r in rows]) * 1000),
              **stats, 'memory_bank_setup_seconds': setup_seconds,
              'device': args.device, 'gpu_name': torch.cuda.get_device_name(args.device),
              'peak_gpu_memory_including_evaluation_mb': torch.cuda.max_memory_allocated(args.device)/1024**2,
              'short_edge': 448, 'input_shapes_hw': sorted({(r['grid_height']*14, r['grid_width']*14) for r in rows}),
              'false_positives': sum(r['label'] == 0 and r['decision'] == 'NG' for r in rows),
              'false_negatives': sum(r['label'] == 1 and r['decision'] == 'OK' for r in rows),
              'timing': read_json(args.output / 'experiment.json')['configuration']['timing']}
    # Persist measured efficiency before any potentially long evaluation.
    atomic_json(folder / 'inference_metrics.json', result)
    atomic_json(folder / 'inference_complete.json', {
        'contract_id': contract_id,
        'artifacts': {p.relative_to(folder).as_posix(): digest(p)
                      for p in sorted(folder.rglob('*')) if p.is_file()
                      and (p.suffix == '.npz' or p.name in {
                          'manifest.json', 'source.json', 'config.json',
                          'calibration.csv', 'predictions.csv', 'inference_metrics.json'})}})
    print(f'Inference saved. Starting full-resolution {args.eval_backend} evaluation...', flush=True)
    if args.eval_backend == 'gpu':
        evaluated = evaluate_saved(args.data_root, folder, rows, category, seed, device=args.device)
    else:
        evaluated = evaluate_saved(args.data_root, folder, rows, category, seed)
    result['peak_gpu_memory_including_evaluation_mb'] = torch.cuda.max_memory_allocated(args.device)/1024**2
    result.update(evaluated)
    save_examples(args.data_root, folder, rows, display_threshold)
    atomic_json(folder / 'metrics.json', result)
    seal_run(folder, contract_id)
    print(json.dumps(result, indent=2), flush=True)


def summarize(output, contract_id):
    from experiment import verified_complete
    from official_evaluation import summary_rows
    rows = []
    for path in sorted(output.glob('*/*/metrics.json')):
        if verified_complete(path.parent, contract_id):
            rows.append(read_json(path))
    if rows:
        write_csv(output / 'per_run.csv', rows)
    write_csv(output / 'summary.csv', summary_rows(rows, CATEGORIES))


def main():
    args = parse_args()
    if digest(OFFICIAL / 'src/detection.py') != digest(PROJECT / 'part2/vendor/detection.py'):
        raise ValueError('Official detection.py differs from the saved project adapter; see part2/README.md.')
    if digest(OFFICIAL / 'src/utils.py') != digest(PROJECT / 'part2/vendor/utils.py'):
        raise ValueError('Official utils.py differs from saved six-category version.')
    if digest(OFFICIAL / 'src/post_eval.py') != digest(PROJECT / 'part2/vendor/post_eval.py'):
        raise ValueError('Official post_eval.py differs from saved Windows-compatible version.')
    print('Checking all 72 Part 1 reference/calibration/test lists (no model loading)...', flush=True)
    protocol = check_protocol(args.data_root, args.baseline)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'protocol_check.json').write_text(json.dumps(protocol, indent=2) + '\n', encoding='utf-8')
    print('PASS: all 72 source lists match; calibration is excluded from references.', flush=True)
    if args.check_only:
        print(f'No model loaded. Report: {args.output / "protocol_check.json"}', flush=True)
        return
    sys.path.insert(0, str(PROJECT / 'tools'))
    sys.path.insert(0, str(PROJECT / 'part1'))
    sys.path.insert(0, str(OFFICIAL))
    import cv2
    import torch
    from experiment import verified_complete
    from src.backbones import get_model
    from src.utils import limit_cpu_threads
    if cv2.__version__ != '4.11.0':
        raise ValueError('Use .venv-part2: OpenCV 4.11.0 is required for this reproduction.')
    if not args.device.startswith('cuda') or not torch.cuda.is_available():
        raise ValueError('CUDA GPU required for feature extraction; FAISS search remains on CPU.')
    torch.cuda.set_device(args.device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    limit_cpu_threads(2)
    print('Verifying all six-category data SHA256 fingerprints against Part 1...', flush=True)
    data_files = verify_data(args.data_root, args.baseline)
    print('Loading official dinov2_vits14 (first use may download source and weights)...', flush=True)
    model = get_model('dinov2_vits14', args.device, smaller_edge_size=448, layers=None)
    contract_id = ensure_contract(args, protocol, data_files, model_provenance(torch), torch)
    summarize(args.output, contract_id)
    for spec in protocol['runs']:
        if spec['category'] not in args.categories or spec['shots'] not in args.shots or spec['seed'] not in args.seeds:
            continue
        folder = args.output / spec['category'] / f'{spec["shots"]}shot_seed{spec["seed"]}'
        if verified_complete(folder, contract_id):
            if not args.resume:
                raise ValueError('Completed run exists; use --resume or a NEW --output directory.')
            print(f'Verified complete; skipping {folder}', flush=True)
            continue
        run_one(args, spec, [(name, label) for name, label in protocol['test_lists'][spec['category']]], model, contract_id)
        summarize(args.output, contract_id)


if __name__ == '__main__':
    main()
