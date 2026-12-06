"""Re-evaluate saved Part 2 predictions using the unchanged official evaluator."""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'part2'))
sys.path.insert(0, str(PROJECT / 'external/AnomalyDINO-main'))
from protocol import digest, read_json, check_protocol, verify_data


def prepare(source):
    import numpy as np
    from src.post_eval import mean_top1p
    source = source.resolve()
    experiment = source.parent.parent / 'experiment.json'
    contract = read_json(experiment)
    manifest = read_json(source / 'manifest.json')
    category, shots, seed = (manifest[k] for k in ['category', 'shots', 'seed'])
    for name, expected in contract['configuration']['code_sha256'].items():
        if digest(PROJECT / name) != expected:
            raise ValueError(f'Source changed since inference: {name}')
    data = PROJECT / 'data/VisA_pytorch/1cls'
    baseline = PROJECT / 'results/part1_gpu'
    protocol = check_protocol(data, baseline)
    spec = next(r for r in protocol['runs'] if (r['category'], r['shots'], r['seed']) == (category, shots, seed))
    if manifest != spec['manifest']:
        raise ValueError('Reference manifest mismatch')
    verify_data(data, baseline)
    with (source / 'predictions.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    expected = protocol['test_lists'][category]
    if [(r['file'], int(r['label'])) for r in rows] != [(f, int(y)) for f, y in expected]:
        raise ValueError('Test list differs from the checked protocol')
    hashes = {name: digest(source / name) for name in ['predictions.csv', 'manifest.json', 'config.json', 'calibration.csv']}
    for row in rows:
        for key in ['original_height', 'original_width', 'grid_height', 'grid_width']:
            row[key] = int(row[key])
        path = (source / row['map']).resolve()
        if not path.is_relative_to(source / 'maps'):
            raise ValueError('Map path escapes source maps directory')
        with np.load(path) as archive:
            patch = archive['patch_distances']
        if patch.shape != (row['grid_height'], row['grid_width']) or not np.isfinite(patch).all():
            raise ValueError(f'Invalid map: {path}')
        if not np.isclose(mean_top1p(patch.flatten()), float(row['score']), rtol=0, atol=1e-12):
            raise ValueError(f'Saved map score differs from prediction: {path}')
        hashes[row['map']] = digest(path)
    return data, category, shots, seed, rows, hashes, contract['id']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=PROJECT / 'results/part2_official_eval/candle/1shot_seed0')
    parser.add_argument('--output', type=Path, default=PROJECT / 'results/part2_reevaluation/candle/1shot_seed0_external')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    print('Checking saved predictions, code, reference selections and data; no model loading...', flush=True)
    data, category, shots, seed, rows, hashes, contract_id = prepare(args.source)
    print(f'PASS: {len(rows)} saved predictions and maps verified.', flush=True)
    if args.check_only:
        return
    output = args.output.resolve()
    allowed = (PROJECT / 'results/part2_reevaluation').resolve()
    if not output.is_relative_to(allowed) or output == allowed:
        raise ValueError('Output must be a run directory under results/part2_reevaluation')
    if output.exists():
        raise ValueError('Output exists. Choose a new --output under results/part2_reevaluation.')
    output.mkdir(parents=True)
    for name in hashes:
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.source / name, target)
        if digest(target) != hashes[name]:
            raise ValueError('Copy checksum mismatch')
    provenance = dict(source=str(args.source.resolve()), source_contract_id=contract_id,
                      input_sha256=hashes, runner_sha256=digest(Path(__file__)),
                      status='evaluation_pending', evaluator='external-sort; official metric definitions', evaluator_sha256=digest(Path(__file__).with_name('external_pixel_metrics.py')), note='Accuracy-only recovery. No model or inference. Original GPU peak and bank setup timing were not saved before the failure; not reconstructed.')
    (output / 'reevaluation.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    from external_pixel_metrics import evaluate_saved
    print('Running full-resolution external-sort evaluation; temporary disk space required.', flush=True)
    metrics = evaluate_saved(data, output, rows, category, seed)
    result = dict(category=category, shots=shots, seed=seed, test_images=len(rows), **metrics)
    (output / 'accuracy_metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    provenance['status'] = 'accuracy_evaluation_complete'
    (output / 'reevaluation.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
