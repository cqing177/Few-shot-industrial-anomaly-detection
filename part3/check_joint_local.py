"""Local preflight, optionally real normal-image FEATURE regression (not calibration)."""
import sys
import shutil
import platform
import importlib.metadata
from pathlib import Path

from joint_features import JointExtractor, VARIANTS
from multilayer import LayerExtractor
from multiscale import ScaleExtractor
from multilayer_protocol import (ROOT, TOL, arguments, check_args, verify_sources,
                                 safe_file, digest)
import cv2
import numpy as np
import torch
from src.utils import get_dataset_info, limit_cpu_threads


def compare(a, b, label):
    if a.shape != b.shape:
        raise ValueError(label + ': shape mismatch')
    error = float(np.max(np.abs(a - b)))
    if error > TOL:
        raise ValueError(f'{label}: {error} > {TOL}; do not relax tolerance automatically')
    return error


def feature_smoke(args, runs):
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    limit_cpu_threads(2)
    extractor = JointExtractor(args.hub_source, args.checkpoint)
    # Old methods share the model, avoiding extra GPU copies and downloads.
    old_scale = ScaleExtractor.__new__(ScaleExtractor)
    old_scale.views = extractor.views
    old_layer = LayerExtractor.__new__(LayerExtractor)
    old_layer.view = extractor.views[448]
    _, _, masking, _ = get_dataset_info('VisA', 'agnostic')
    torch.cuda.reset_peak_memory_stats()
    rows = []
    for run in runs:
        manifest = run['manifest']
        # Two fixed NORMAL TRAIN images, no image selection by performance.
        for name in (manifest['references'][0], manifest['calibration'][0]):
            path = safe_file(args.data_root, name, normal_only=True)
            im = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if im is None: raise FileNotFoundError(path)
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            values = {}
            masks = {}
            for v in VARIANTS:
                np.random.seed(0)
                torch.manual_seed(0)
                f, raw, grid, geometry = extractor.extract(im, v)
                np.random.seed(0)
                keep = extractor.mask(raw, grid, v, masking[run['category']])
                if keep.shape != (len(f),) or not keep.any():
                    raise ValueError('Invalid or empty PCA mask: ' + name)
                values[v] = (f, raw, grid)
                masks[v] = keep
                row = dict(file=name, variant=v, grid=list(grid),
                           foreground_patches=int(keep.sum()),
                           max_feature_regression_error=None, max_raw_regression_error=None,
                           **geometry)
                if v in ('single448', 'single672', 'fused448_672', 'ml6912'):
                    old = old_layer if v == 'ml6912' else old_scale
                    expected, old_raw, old_grid, _ = old.extract(im, v)
                    if old_grid != grid: raise ValueError('Old grid mismatch')
                    row['max_feature_regression_error'] = compare(f, expected, v)
                    row['max_raw_regression_error'] = compare(raw, old_raw, v + ' raw')
                    np.random.seed(0)
                    old_mask = old.mask(old_raw, grid, v, masking[run['category']])
                    if not np.array_equal(old_mask, keep):
                        raise ValueError('Old PCA mask mismatch: ' + v)
                else:
                    compare(np.linalg.norm(f, axis=1), np.ones(len(f)), v + ' unit vectors')
                rows.append(row)
            for v in ('fused448_672', 'ml6912_672', 'ml6912_448_672'):
                compare(values[v][1], values['single672'][1], v + ' high raw')
                if not np.array_equal(masks[v], masks['single672']):
                    raise ValueError('High-resolution masks differ: ' + v)
            if not np.array_equal(masks['ml6912'], masks['single448']):
                raise ValueError('448 masks differ')
            print('FEATURE PASS ' + name, flush=True)
    return dict(status='PASS', normal_images=len(runs) * 2, rows=rows,
                regression_tolerance=TOL,
                peak_gpu_allocated_mib=torch.cuda.max_memory_allocated() / 1024**2,
                limitations='Feature/PCA regression only; no bank, scores, threshold, '
                            '8-shot resource validation or detection metrics. This peak is diagnostic, not benchmark.')


def main():
    p = arguments(__doc__)
    hub = Path(torch.hub.get_dir())
    p.set_defaults(hub_source=hub/'facebookresearch_dinov2_main',
                   checkpoint=hub/'checkpoints/dinov2_vits14_pretrain.pth')
    p.add_argument('--feature-smoke', action='store_true',
                   help='Load model and compare six variants on two normal training images/category')
    p.add_argument('--output', type=Path,
                   help='Optional new results/part3_joint_* folder for the report; never overwrite')
    args = p.parse_args()
    check_args(args)
    if args.output:
        args.output = args.output.resolve()
        if args.output.parent != (ROOT/'results').resolve() or not args.output.name.startswith('part3_joint_'):
            p.error('Use a dedicated results/part3_joint_* directory')
        if args.output.exists() and any(args.output.iterdir()):
            p.error('Preserve previous report; specify a new empty --output')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; use the existing .venv-part2 environment')
    print('Checking original code, checkpoint and NORMAL source manifests...', flush=True)
    source, runs = verify_sources(args, normal_only=True)
    libraries = {n: importlib.metadata.version(n) for n in
                 ('torch','torchvision','numpy','Pillow','scipy','opencv-python','faiss-cpu','scikit-learn')}
    filenames = ['part3/joint_features.py','part3/check_joint_local.py','part3/test_joint_features.py',
                 'part3/multilayer.py','part3/multilayer_protocol.py','part3/multiscale.py']
    report = dict(status='PASS', stage='normal_source_preflight',
                  python=sys.executable, platform=platform.platform(), libraries=libraries,
                  gpu=torch.cuda.get_device_name(0),
                  gpu_total_mib=torch.cuda.get_device_properties(0).total_memory/1024**2,
                  disk_free_gib=shutil.disk_usage(ROOT).free/1024**3,
                  source_contract=source['id'], categories=args.categories,
                  normal_manifests=len(runs), test_images_read=0,
                  code_sha256={n:digest(ROOT/n) for n in filenames},
                  feature_smoke={'status':'NOT_RUN'})
    if args.feature_smoke:
        report['feature_smoke'] = feature_smoke(args, runs)
        report['stage'] = 'normal_feature_regression'
    if args.output:
        import json
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output/'check.json').write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    print('LOCAL CHECK PASS', flush=True)
    print('GPU: ' + report['gpu'])
    print('Normal manifests: ' + str(len(runs)))
    print('Test images read: 0')
    print('Feature regression: ' + report['feature_smoke']['status'])
    if args.output: print('Report: ' + str(args.output/'check.json'))


if __name__ == '__main__':
    main()
