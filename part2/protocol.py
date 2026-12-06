"""Read-only protocol checks; stdlib only, without model or CUDA imports."""
import csv
import hashlib
import json
from pathlib import Path

CATEGORIES = ['candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum']
SHOTS = [1, 2, 4, 8]
SEEDS = [0, 1, 2]
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def image_files(folder):
    return sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)


def validate_manifest(manifest, root, category, shots, seed):
    expected_fields = {'category': category, 'shots': shots, 'seed': seed, 'short_edge': 448}
    for key, value in expected_fields.items():
        if manifest.get(key) != value:
            raise ValueError(f'Manifest {key} mismatch for {category}/{shots}shot_seed{seed}')
    training = image_files(root / category / 'train/good')
    if len(training) < 20 + (seed + 1) * shots:
        raise ValueError(f'Insufficient training files: {category}')
    expected_calibration = [p.relative_to(root).as_posix() for p in training[:20]]
    expected_references = [p.relative_to(root).as_posix() for p in training[20:][seed * shots:(seed + 1) * shots]]
    if manifest.get('calibration') != expected_calibration or manifest.get('references') != expected_references:
        raise ValueError(f'Reference/calibration list differs from Part 1 protocol: {category}/{shots}/{seed}')
    return manifest


def check_protocol(root, baseline):
    """Check all 72 lists and their sealed Part 1 provenance before model loading.

    This intentionally checks filenames and the three source artifacts per run.
    Dataset content hashes are checked separately before an actual experiment.
    """
    source_contract = read_json(baseline / 'experiment.json')
    source_id = source_contract.pop('id')
    actual_id = hashlib.sha256(json.dumps(source_contract, sort_keys=True).encode()).hexdigest()
    if source_id != actual_id:
        raise ValueError('Part 1 experiment contract checksum mismatch')
    runs, test_lists = [], {}
    for category in CATEGORIES:
        expected_tests = []
        for label in ['good', 'bad']:
            for path in image_files(root / category / 'test' / label):
                expected_tests.append((path.relative_to(root).as_posix(), int(label == 'bad')))
                if label == 'bad' and not (root / category / 'ground_truth/bad' / f'{path.stem}.png').is_file():
                    raise ValueError(f'Missing mask: {path}')
        if not any(label == 0 for _, label in expected_tests) or not any(label == 1 for _, label in expected_tests):
            raise ValueError(f'Need both normal and anomalous test images: {category}')
        test_lists[category] = expected_tests
        for shots in SHOTS:
            for seed in SEEDS:
                folder = baseline / category / f'{shots}shot_seed{seed}'
                stamp = read_json(folder / 'complete.json')
                if stamp['contract_id'] != source_id:
                    raise ValueError(f'Mismatched Part 1 completion contract: {folder}')
                for name in ['manifest.json', 'predictions.csv', 'metrics.json']:
                    if stamp['artifacts'].get(name) != digest(folder / name):
                        raise ValueError(f'Modified Part 1 source artifact: {folder / name}')
                manifest = validate_manifest(read_json(folder / 'manifest.json'), root, category, shots, seed)
                with (folder / 'predictions.csv').open(encoding='utf-8-sig', newline='') as stream:
                    predictions = list(csv.DictReader(stream))
                actual = [(r['file'], int(r['label'])) for r in predictions]
                if actual != expected_tests:
                    raise ValueError(f'Test list/order differs from Part 1: {folder}')
                if read_json(folder / 'metrics.json')['contract_id'] != source_id:
                    raise ValueError(f'Mismatched Part 1 metrics contract: {folder}')
                runs.append({'category': category, 'shots': shots, 'seed': seed, 'manifest': manifest,
                             'source_manifest_sha256': digest(folder / 'manifest.json')})
    return {'status': 'PASS', 'runs_checked': len(runs), 'baseline_contract_id': source_id,
            'scope': 'All 72 sealed source manifests/prediction lists/metrics; filenames only, no model and no dataset content hashing.',
            'runs': runs, 'test_lists': test_lists}


def verify_data(root, baseline):
    """Verify all six categories against the original Part 1 data fingerprints."""
    contract = read_json(baseline / 'experiment.json')
    expected = {r['file']: r for r in contract['data_files']}
    actual = {p.relative_to(root).as_posix(): p for category in CATEGORIES
              for p in (root / category).rglob('*') if p.is_file()}
    if set(expected) != set(actual):
        raise ValueError('Dataset file inventory differs from Part 1')
    for name, path in actual.items():
        record = expected[name]
        if path.stat().st_size != record['bytes'] or digest(path) != record['sha256']:
            raise ValueError(f'Dataset content changed since Part 1: {name}')
    return contract['data_files']
