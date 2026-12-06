"""CPU-only regression guard tests; no model, images, or CUDA invocation."""
import copy
import unittest
from validate_joint import compare_calibration, compare_peers, check_rows, TOL


class ValidationGuards(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(file="candle/train/good/0000.JPG", score=.1, mask_sha256="a"),
                     dict(file="candle/train/good/0001.JPG", score=.2, mask_sha256="b")]

    def test_identical_scores_and_threshold_pass(self):
        result = compare_calibration(self.rows, .195, copy.deepcopy(self.rows), .195)
        self.assertEqual(result["max_score_error"], 0)
        self.assertEqual(result["decisions"], "PASS")

    def test_calibration_order_and_count_rejected(self):
        for rows in (self.rows[::-1], self.rows[:1], self.rows + self.rows[:1]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                check_rows(rows, [r["file"] for r in self.rows])

    def test_nonfinite_scores_and_threshold_rejected(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            rows = copy.deepcopy(self.rows)
            rows[0]["score"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                compare_calibration(self.rows, .195, rows, .195)
            with self.assertRaises(ValueError):
                compare_calibration(self.rows, .195, self.rows, value)

    def test_score_and_threshold_tolerance_enforced(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["score"] += 2*TOL
        with self.assertRaises(ValueError):
            compare_calibration(self.rows, .195, rows, .195)
        with self.assertRaises(ValueError):
            compare_calibration(self.rows, .195, self.rows, .195+2*TOL)

    def test_decision_flip_within_tolerance_rejected(self):
        rows = copy.deepcopy(self.rows)
        rows[1]["score"] -= TOL/4
        with self.assertRaises(ValueError):
            compare_calibration(self.rows, .2-TOL/8, rows, .2-TOL/8)

    def test_old_mask_difference_rejected(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["mask_sha256"] = "changed"
        with self.assertRaises(ValueError):
            compare_calibration(self.rows, .195, rows, .195)

    def test_high_resolution_bank_and_mask_pairs(self):
        variants = ("ml6912_672", "ml6912_448_672")
        results = {v: dict(memory_bank_patches=100, memory_bank_mib=.1) for v in variants}
        rows = {v: copy.deepcopy(self.rows) for v in variants}
        compare_peers(results, rows, variants)
        results[variants[1]]["memory_bank_patches"] = 101
        with self.assertRaises(ValueError):
            compare_peers(results, rows, variants)
        results[variants[1]]["memory_bank_patches"] = 100
        rows[variants[1]][0]["mask_sha256"] = "changed"
        with self.assertRaises(ValueError):
            compare_peers(results, rows, variants)


if __name__ == "__main__":
    unittest.main()
