"""Normal-only template baseline. Run from the project root; see README.md."""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from gpu_metrics import pixel_metrics, image_metrics
from experiment_ecc import atomic_json, ensure_contract, seal_run, verified_complete, summary_rows
from alignment import ECCGPUDetector, ECC_SETTINGS, align_reference

CATEGORIES = ['candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum']
EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def files(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXTENSIONS)


def load_image(path, size=448, mask=False):
    # Match official DINOv2 spatial preprocessing: bicubic short-edge resize,
    # then crop bottom/right to multiples of 14. RGB difference uses [0,1],
    # whereas DINO features additionally require ImageNet channel normalization.
    with Image.open(path) as source:
        image = source.convert('L' if mask else 'RGB')
        w, h = image.size
        nw, nh = (size, int(size*h/w)) if w <= h else (int(size*w/h), size)
        image = image.resize((nw, nh), Image.Resampling.NEAREST if mask else Image.Resampling.BICUBIC)
        arr = np.asarray(image)[:nh-nh % 14, :nw-nw % 14]
    return (arr > 0) if mask else arr.astype(np.float32) / 255


def predict_cpu_reference(image, references):
    best, best_mean, best_index = None, float('inf'), None
    for index, reference in enumerate(references):
        if reference.shape != image.shape:
            raise ValueError('Reference and query geometry differ; do not silently distort images.')
        difference = np.abs(image-reference).mean(axis=2)
        distance = float(difference.mean())
        if distance < best_mean:
            best, best_mean, best_index = difference, distance, index
    amap = cv2.GaussianBlur(best, (0, 0), 2.0)
    flat = amap.ravel()
    k = max(1, int(np.ceil(flat.size * 0.01)))
    score = float(np.partition(flat, flat.size-k)[-k:].mean())
    return amap, score, best_index


class GPUDetector:
    def __init__(self, references, device='cuda:0'):
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA GPU is required; no silent CPU fallback.')
        self.device = torch.device(device)
        self.references = torch.as_tensor(np.stack(references), device=self.device)
        x = torch.arange(-8, 9, device=self.device, dtype=torch.float32)
        kernel = torch.exp(-x.square()/8)
        kernel /= kernel.sum()
        self.kernel_h = kernel.reshape(1,1,1,17)
        self.kernel_v = kernel.reshape(1,1,17,1)

    @torch.inference_mode()
    def __call__(self, image):
        query = torch.as_tensor(image, device=self.device)
        if tuple(query.shape) != tuple(self.references.shape[1:]):
            raise ValueError('Query/reference geometry differs')
        difference = (self.references-query).abs().mean(dim=-1)
        nearest = difference.mean(dim=(-2,-1)).argmin()
        best = difference[nearest][None,None]
        smooth = F.conv2d(F.pad(best,(8,8,0,0),mode='reflect'),self.kernel_h)
        smooth = F.conv2d(F.pad(smooth,(0,0,8,8),mode='reflect'),self.kernel_v)[0,0]
        score = smooth.flatten().topk(max(1,int(np.ceil(smooth.numel()*0.01)))).values.mean()
        return smooth.cpu().numpy(), score.item(), nearest.item()


def predict(image, references):
    # Public convenience API; production keeps references resident on GPU.
    return GPUDetector(references)(image)


def write_json(path, value):
    atomic_json(path, value)


def write_csv(path, rows):
    if rows:
        with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def exact_pixel_auc(pairs):
    """Exact rank AUROC with ties; retain only positive scores in RAM.

    pairs is a callable yielding (score map, bool mask). Every normal pixel,
    including every pixel in normal test images, contributes to the metric.
    """
    positive = np.concatenate([scores[mask] for scores, mask in pairs() if mask.any()])
    positive.sort()
    if not positive.size:
        raise ValueError('Pixel AUROC requires positive pixels')
    wins, negatives = 0.0, 0
    for scores, mask in pairs():
        values = scores[~mask]
        left = np.searchsorted(positive, values, side='left')
        right = np.searchsorted(positive, values, side='right')
        wins += float(np.sum(positive.size-right, dtype=np.float64))
        wins += 0.5*float(np.sum(right-left, dtype=np.float64))
        negatives += values.size
    if negatives == 0:
        raise ValueError('Pixel AUROC requires negative pixels')
    return wins/(positive.size*negatives)


def panel(path, image, reference, mask, amap, score, threshold, pixel_threshold, label):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # One fixed scale for ALL images in a run, estimated only from calibration.
    vmax = max(pixel_threshold, 1e-6)
    region = (amap > pixel_threshold).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    region = cv2.morphologyEx(region, cv2.MORPH_OPEN, kernel)
    region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, kernel)
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.6), layout='constrained')
    for ax in axes:
        ax.axis('off')
    axes[0].imshow(image); axes[0].set_title('Input')
    axes[1].imshow(reference); axes[1].set_title('Selected template after ECC/fallback')
    axes[2].imshow(mask, cmap='gray', vmin=0, vmax=1); axes[2].set_title('Ground truth' if label != 'unknown' else 'No ground truth')
    axes[3].imshow(image)
    heat = axes[3].imshow(amap, cmap='turbo', vmin=0, vmax=vmax, alpha=0.65)
    axes[3].set_title('Anomaly heatmap')
    axes[4].imshow(region, cmap='gray', vmin=0, vmax=1); axes[4].set_title('Demo regions (morphology)')
    fig.colorbar(heat, ax=axes[3], fraction=0.04)
    fig.suptitle(f'Truth: {label} | Prediction: {"NG" if score > threshold else "OK"} | score={score:.4f} | threshold={threshold:.4f}')
    fig.savefig(path, dpi=130)
    plt.close(fig)


def prepare_manifest(root, category, shots, seed, size):
    train = files(root/category/'train/good')
    if len(train) < 20+(seed+1)*shots:
        raise ValueError(f'Not enough normal training images for {category}')
    calibration, eligible = train[:20], train[20:]
    # Current official AnomalyDINO uses deterministic disjoint blocks, not RNG.
    refs = eligible[seed*shots:(seed+1)*shots]
    return {'category': category, 'shots': shots, 'seed': seed, 'short_edge': size,
            'geometry': 'PIL bicubic short-edge resize; bottom/right crop to multiple of 14',
            'sampling': 'sorted eligible files [seed*shots:(seed+1)*shots], as official code',
            'calibration': [p.relative_to(root).as_posix() for p in calibration],
            'references': [p.relative_to(root).as_posix() for p in refs]}


def run(root, output, category, shots, seed, size, device, contract_id):
    folder = output/category/f'{shots}shot_seed{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    manifest = prepare_manifest(root, category, shots, seed, size)
    baseline_manifest = Path('results/part1_gpu')/category/f'{shots}shot_seed{seed}'/'manifest.json'
    if json.loads(baseline_manifest.read_text(encoding='utf-8')) != manifest:
        raise ValueError('Reference/calibration manifest differs from baseline')
    write_json(folder/'manifest.json', manifest)
    refs = [load_image(root/p, size) for p in manifest['references']]
    detector = ECCGPUDetector(refs, device)
    calibration_rows, cal_maps = [], []
    for name in manifest['calibration']:
        amap, score, _ = detector(load_image(root/name, size))
        calibration_rows.append({'file': name, 'score': score})
        cal_maps.append(amap.ravel())
    threshold = float(np.percentile([r['score'] for r in calibration_rows], 95))
    pixel_threshold = float(np.percentile(np.concatenate(cal_maps), 99))
    del cal_maps
    write_csv(folder/'calibration.csv', calibration_rows)
    config = {'alignment': ECC_SETTINGS, 'threshold': threshold, 'pixel_display_threshold': pixel_threshold,
              'smoothing_sigma': 2.0, 'image_score': 'mean of largest ceil(1% of pixels)',
              'pixel_metric_grid': 'original image/mask resolution; bilinear upsample continuous map as in official AnomalyDINO',
              'pixel_display_rule': '99th percentile of calibration pixels; 3x3 open then close',
              'normalization': 'RGB/255; no per-test-image score normalization'}
    write_json(folder/'config.json', config)
    (folder/'maps').mkdir(exist_ok=True)
    (folder/'examples').mkdir(exist_ok=True)
    for _ in range(5):
        detector(refs[0])
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    shapes = set()
    rows = []
    for label in ['good', 'bad']:
        tests = files(root/category/'test'/label)
        for i, path in enumerate(tests):
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            image = load_image(path, size)
            amap, score, nearest = detector(image)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter()-start
            shapes.add(tuple(image.shape[:2]))
            if not np.isfinite(amap).all() or not np.isfinite(score):
                raise ValueError("Nonfinite prediction")
            mask = (load_image(root/category/'ground_truth/bad'/f'{path.stem}.png', size, True)
                    if label == 'bad' else np.zeros(amap.shape, dtype=bool))
            if mask.shape != amap.shape:
                raise ValueError(f'Mask mismatch: {path}')
            name = f'{label}_{path.stem}'
            np.savez_compressed(folder/'maps'/f'{name}.npz', anomaly_map=amap)
            rows.append({'file': path.relative_to(root).as_posix(), 'label': int(label == 'bad'),
                         'score': score, 'threshold': threshold, 'decision': 'NG' if score > threshold else 'OK',
                         'nearest_reference': manifest['references'][nearest], 'seconds': elapsed,
                         'map': f'maps/{name}.npz',
                         'alignment_selected': json.dumps(detector.last_alignment[nearest]),
                         'alignment_all': json.dumps(detector.last_alignment)})
            if (i+1) % 50 == 0:
                print(f'{category} {shots}-shot seed={seed}: {label} {i+1}/{len(tests)}', flush=True)
    inference_peak = torch.cuda.max_memory_allocated(device)/1024**2
    inference_reserved = torch.cuda.max_memory_reserved(device)/1024**2
    expected = sum(len(files(root/category/'test'/label)) for label in ['good','bad'])
    if len(rows) != expected or len({r['file'] for r in rows}) != expected:
        raise ValueError('Incomplete/duplicate predictions')
    write_csv(folder/'predictions.csv', rows)
    print('Computing exact GPU pixel AUROC, AP and AUPRO@0.30...', flush=True)
    def native_pairs():
        for row in rows:
            with Image.open(root/row['file']) as im:
                w, h = im.size
            amap = np.load(folder/row['map'])['anomaly_map']
            amap = F.interpolate(torch.as_tensor(amap, device=device)[None,None], size=(h,w), mode='bilinear', align_corners=False)[0,0]
            if row['label']:
                with Image.open(root/category/'ground_truth/bad'/f'{Path(row["file"]).stem}.png') as im:
                    mask = np.asarray(im.convert('L')) > 0
            else:
                mask = np.zeros((h, w), bool)
            if mask.shape != amap.shape:
                raise ValueError('Native mask/image dimensions differ')
            yield amap, mask
    segmentation = pixel_metrics(native_pairs, device)
    classification = image_metrics([r["label"] for r in rows], [r["score"] for r in rows], device)
    result = {'category': category, 'shots': shots, 'seed': seed, 'test_images': len(rows),
              **classification, **segmentation, 'threshold': threshold,
              'contract_id': contract_id, 'alignment': ECC_SETTINGS,
              'aligned_template_pairs': sum(sum(d['status']=='aligned' for d in json.loads(r['alignment_all'])) for r in rows),
              'fallback_template_pairs': sum(sum(d['status']=='fallback' for d in json.loads(r['alignment_all'])) for r in rows),
              'mean_inference_ms': 1000*float(np.mean([r['seconds'] for r in rows])),
              'device': device, 'gpu_name': torch.cuda.get_device_name(device),
              'peak_gpu_memory_mb': inference_peak, 'peak_gpu_reserved_mb': inference_reserved,
              'peak_gpu_memory_including_evaluation_mb': torch.cuda.max_memory_allocated(device)/1024**2,
              'short_edge': size, 'input_shapes_hw': sorted(shapes), 'warmup_iterations': 5,
              'timing': 'synchronized wall time: CPU image decode/resize/ECC, host-device transfers, GPU difference/smoothing/aggregation; no learned feature extraction; excludes warmup, reference setup, saving and metrics',
              'false_positives': sum(r['label']==0 and r['decision']=='NG' for r in rows),
              'false_negatives': sum(r['label']==1 and r['decision']=='OK' for r in rows)}
    # Post-evaluation selection for explanation ONLY; never changes the model.
    good = sorted((r for r in rows if r['label']==0), key=lambda r:r['score'], reverse=True)
    bad = sorted((r for r in rows if r['label']==1), key=lambda r:r['score'])
    selected = good[:2]+bad[:2]+bad[-1:]
    for idx, row in enumerate(selected):
        image = load_image(root/row['file'], size)
        mask = load_image(root/category/'ground_truth/bad'/f'{Path(row["file"]).stem}.png', size, True) if row['label'] else np.zeros(image.shape[:2], bool)
        amap = np.load(folder/row['map'])['anomaly_map']
        panel(folder/'examples'/f'{idx+1}_{Path(row["map"]).stem}.png', image,
              align_reference(image, load_image(root/row['nearest_reference'], size))[0], mask, amap, row['score'], threshold,
              pixel_threshold, 'anomaly' if row['label'] else 'normal')
    write_csv(folder/'selected_examples.csv', selected)
    write_json(folder/'metrics.json', result)
    seal_run(folder, contract_id)
    print(json.dumps(result, indent=2), flush=True)
    return result


def summarize(output, contract_id):
    rows = []
    for path in sorted(output.glob('*/*/metrics.json')):
        if verified_complete(path.parent, contract_id):
            row = json.loads(path.read_text(encoding='utf-8'))
            if row['contract_id'] != contract_id:
                raise ValueError('Mixed experiment contracts')
            rows.append(row)
    write_csv(output/'per_run.csv', rows)
    write_csv(output/'summary.csv', summary_rows(rows, CATEGORIES))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', type=Path, default=Path('data/VisA_pytorch/1cls'))
    p.add_argument('--output', type=Path, default=Path('results/part1_ecc'))
    p.add_argument('--categories', nargs='+', choices=CATEGORIES, default=['candle'])
    p.add_argument('--shots', nargs='+', type=int, choices=[1,2,4,8], default=[1])
    p.add_argument('--seeds', nargs='+', type=int, choices=[0,1,2], default=[0])
    p.add_argument('--size', type=int, default=448)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--image', type=Path, help='Single image demo; uses first category/shot/seed completed run')
    args = p.parse_args()
    cv2.setNumThreads(2)
    if args.size < 28 or not args.device.startswith('cuda') or not torch.cuda.is_available():
        p.error('Require CUDA GPU and size >= 28; no CPU fallback.')
    torch.cuda.set_device(args.device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    print('Checking code/configuration and SHA256 data fingerprints...', flush=True)
    contract_id = ensure_contract(args.output, args.data_root, CATEGORIES, args.size,
                                  args.device, torch.cuda.get_device_name(args.device))
    if args.image:
        folder = args.output/args.categories[0]/f'{args.shots[0]}shot_seed{args.seeds[0]}'
        if not verified_complete(folder, contract_id):
            raise ValueError('Complete the selected experiment before running its demo.')
        manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
        config = json.loads((folder/'config.json').read_text(encoding='utf-8'))
        image = load_image(args.image, manifest['short_edge'])
        refs = [load_image(args.data_root/name, manifest['short_edge']) for name in manifest['references']]
        amap, score, nearest = ECCGPUDetector(refs, args.device)(image)
        panel(folder/'demo.png', image, refs[nearest], np.zeros(amap.shape), amap, score,
              config['threshold'], config['pixel_display_threshold'], 'unknown')
        print(f'Score={score:.6f}, threshold={config["threshold"]:.6f}, decision={"NG" if score > config["threshold"] else "OK"}')
        print(f'Demo saved to {folder / "demo.png"}')
        return
    summarize(args.output, contract_id)
    for category in args.categories:
        for shots in args.shots:
            for seed in args.seeds:
                folder = args.output/category/f'{shots}shot_seed{seed}'
                if verified_complete(folder, contract_id):
                    if not args.resume:
                        raise ValueError('Completed run exists. Use --resume or a new --output.')
                    print(f'Verified complete, skipping: {folder}', flush=True)
                    continue
                run(args.data_root, args.output, category, shots, seed, args.size, args.device, contract_id)
    summarize(args.output, contract_id)


if __name__ == '__main__':
    main()
