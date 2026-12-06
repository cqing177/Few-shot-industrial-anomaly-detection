"""Protocol regression tests: stdlib only, no model, CUDA or downloads."""
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from protocol import CATEGORIES, SHOTS, SEEDS, check_protocol, digest, validate_manifest, verify_data


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'data'
        self.baseline = Path(self.temp.name) / 'baseline'
        self.contract = {'configuration': {}, 'data_files': []}
        for category in CATEGORIES:
            for group, count, suffix in [('train/good', 44, '.JPG'), ('test/good', 2, '.JPG'),
                                         ('test/bad', 3, '.JPG'), ('ground_truth/bad', 3, '.png')]:
                directory = self.root / category / group
                directory.mkdir(parents=True)
                for i in range(count):
                    path = directory / f'{i:04d}{suffix}'
                    path.write_bytes(b'fixture')
                    self.contract['data_files'].append({'file': path.relative_to(self.root).as_posix(),
                                                       'bytes': path.stat().st_size, 'sha256': digest(path)})
        self.contract['id'] = hashlib.sha256(json.dumps(self.contract, sort_keys=True).encode()).hexdigest()
        write_json(self.baseline / 'experiment.json', self.contract)
        for category in CATEGORIES:
            for shots in SHOTS:
                for seed in SEEDS:
                    folder = self.baseline / category / f'{shots}shot_seed{seed}'
                    manifest = {'category': category, 'shots': shots, 'seed': seed, 'short_edge': 448,
                                'calibration': [f'{category}/train/good/{i:04d}.JPG' for i in range(20)],
                                'references': [f'{category}/train/good/{i:04d}.JPG'
                                               for i in range(20 + seed*shots, 20 + (seed+1)*shots)]}
                    write_json(folder / 'manifest.json', manifest)
                    write_json(folder / 'metrics.json', {'contract_id': self.contract['id']})
                    with (folder / 'predictions.csv').open('w', newline='', encoding='utf-8') as stream:
                        writer = csv.DictWriter(stream, fieldnames=['file', 'label'])
                        writer.writeheader()
                        for label, count in [('good', 2), ('bad', 3)]:
                            writer.writerows({'file': f'{category}/test/{label}/{i:04d}.JPG',
                                              'label': int(label == 'bad')} for i in range(count))
                    write_json(folder / 'complete.json', {'contract_id': self.contract['id'],
                               'artifacts': {name: digest(folder / name) for name in ['manifest.json', 'metrics.json', 'predictions.csv']}})

    def test_all_72_protocols_and_data_match(self):
        report = check_protocol(self.root, self.baseline)
        self.assertEqual(report['runs_checked'], 72)
        self.assertEqual(report['status'], 'PASS')
        self.assertEqual(len(verify_data(self.root, self.baseline)), len(self.contract['data_files']))

    def test_calibration_leak_and_path_escape_rejected(self):
        manifest = json.loads((self.baseline / 'candle/1shot_seed0/manifest.json').read_text())
        for invalid in ['candle/train/good/0000.JPG', '../outside.JPG']:
            with self.subTest(invalid=invalid):
                manifest['references'] = [invalid]
                with self.assertRaises(ValueError):
                    validate_manifest(manifest, self.root, 'candle', 1, 0)

    def test_wrong_seed_block_rejected(self):
        manifest = json.loads((self.baseline / 'candle/2shot_seed1/manifest.json').read_text())
        manifest['references'].reverse()
        with self.assertRaises(ValueError):
            validate_manifest(manifest, self.root, 'candle', 2, 1)

    def test_modified_sealed_manifest_rejected(self):
        path = self.baseline / 'candle/1shot_seed0/manifest.json'
        path.write_text(path.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'Modified Part 1'):
            check_protocol(self.root, self.baseline)

    def test_missing_mask_rejected(self):
        (self.root / 'candle/ground_truth/bad/0000.png').unlink()
        with self.assertRaisesRegex(ValueError, 'Missing mask'):
            check_protocol(self.root, self.baseline)

    def test_same_size_data_corruption_rejected(self):
        (self.root / 'candle/train/good/0000.JPG').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Dataset content changed'):
            verify_data(self.root, self.baseline)


if __name__ == '__main__':
    unittest.main()
