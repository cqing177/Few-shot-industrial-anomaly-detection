"""CPU-only study schedule, sealed resume, pairing and summary checks."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import evaluate_joint as e


class JointEvaluationTests(unittest.TestCase):
    def test_fixed_144_unique_runs_and_two_run_pilot(self):
        jobs = list(e.jobs())
        self.assertEqual(len(jobs), 144)
        self.assertEqual(len(set(jobs)), 144)
        self.assertEqual(list(e.jobs(["candle"], [1], [0])),
                         [("candle", 1, 0, v) for v in e.NEW_VARIANTS])

    def test_contract_edit_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"experiment.json"
            contract = dict(shots=[1, 2, 4, 8], variants=list(e.NEW_VARIANTS))
            contract["id"] = e.identity(contract)
            e.atomic_json(path, contract)
            self.assertEqual(e.read_contract(path), contract)
            contract["shots"] = [1]
            e.atomic_json(path, contract)
            with self.assertRaises(ValueError):
                e.read_contract(path)

    def inference_fixture(self, folder):
        (folder/"maps").mkdir()
        (folder/"maps/a.npz").write_bytes(b"map fixture, checksum test only")
        for name in e.INFERENCE_FILES:
            if name != "predictions.csv":
                (folder/name).write_text("{}", encoding="utf-8")
        e.shared.write_csv(folder/"predictions.csv", [dict(file="a", map="maps/a.npz")])
        files = [folder/n for n in (*e.INFERENCE_FILES, "maps/a.npz")]
        stamp = dict(contract_id="id", artifacts={p.relative_to(folder).as_posix(): e.digest(p) for p in files})
        e.atomic_json(folder/"inference_complete.json", stamp)
        return stamp

    def test_inference_can_resume_without_metrics_but_not_with_corrupt_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertFalse(e.verify_inference(folder, "id"))
            self.inference_fixture(folder)
            self.assertFalse((folder/"metrics.json").exists())
            self.assertTrue(e.verify_inference(folder, "id"))
            (folder/"maps/a.npz").write_bytes(b"modified")
            with self.assertRaises(ValueError):
                e.verify_inference(folder, "id")

    def test_missing_required_sealed_file_and_wrong_id_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            stamp = self.inference_fixture(folder)
            with self.assertRaises(ValueError):
                e.verify_inference(folder, "different")
            del stamp["artifacts"]["calibration.csv"]
            e.atomic_json(folder/"inference_complete.json", stamp)
            with self.assertRaises(ValueError):
                e.verify_inference(folder, "id")

    def test_prediction_map_must_be_sealed(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            stamp = self.inference_fixture(folder)
            del stamp["artifacts"]["maps/a.npz"]
            e.atomic_json(folder/"inference_complete.json", stamp)
            with self.assertRaises(ValueError):
                e.verify_inference(folder, "id")

    def test_scale_control_mask_and_bank_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, peer = Path(tmp)/"new", Path(tmp)/"old"
            row = dict(file="a", mask_sha256="same")
            for path in (folder, peer):
                path.mkdir()
                e.atomic_json(path/"manifest.json", dict(references=["ref"], calibration=["a"]))
                e.atomic_json(path/"inference_metrics.json", dict(memory_bank_mib=2., memory_bank_patches=12))
                for name in ("calibration.csv", "predictions.csv"):
                    e.shared.write_csv(path/name, [row])
            self.assertEqual(e.paired_control(folder, peer), "PASS")
            e.atomic_json(folder/"inference_metrics.json", dict(memory_bank_mib=2., memory_bank_patches=13))
            with self.assertRaises(ValueError):
                e.paired_control(folder, peer)
            e.atomic_json(folder/"inference_metrics.json", dict(memory_bank_mib=2., memory_bank_patches=12))
            e.shared.write_csv(folder/"predictions.csv", [dict(file="a", mask_sha256="changed")])
            with self.assertRaises(ValueError):
                e.paired_control(folder, peer)

    def test_macro_mean_and_incomplete_progress(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(e.shared, "VARIANTS", e.NEW_VARIANTS):
            root = Path(tmp)
            for i, category in enumerate(e.CATEGORIES):
                for seed in e.SEEDS:
                    folder = root/e.NEW_VARIANTS[0]/category/f"1shot_seed{seed}"
                    folder.mkdir(parents=True)
                    result = dict(category=category, variant=e.NEW_VARIANTS[0], shots=1, seed=seed)
                    result.update({m: .1*i + .01*seed for m in e.shared.METRICS})
                    e.atomic_json(folder/"metrics.json", result)
                    e.seal_run(folder, "id")
            progress = e.summarize(root, "id")
            self.assertEqual((progress["status"], progress["completed_runs"], progress["expected_runs"]),
                             ("PARTIAL", 18, 144))
            rows = e.read_csv(root/"summary.csv")
            macro = next(r for r in rows if r["variant"] == e.NEW_VARIANTS[0]
                         and r["category"] == "six_category_macro" and r["shots"] == "1")
            self.assertAlmostEqual(float(macro["image_auroc_mean"]), .26)
            self.assertAlmostEqual(float(macro["image_auroc_std_population"]), (.0002/3)**.5)
            other = next(r for r in rows if r["variant"] == e.NEW_VARIANTS[1])
            self.assertEqual(other["image_auroc_mean"], "")


if __name__ == "__main__":
    unittest.main()
