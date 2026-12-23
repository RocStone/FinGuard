"""Unit tests for two-step label-free threshold calibration."""
from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finguard.calibration import (
    CalibrationResult,
    ThresholdCalibrator,
    align_with_clean_anchors,
    calibrated_prob,
    compute_source_calibration,
    extract_clean_prose_anchors,
)


class TestCalibration(unittest.TestCase):
    def test_prior_shift_and_fixed_fpr_quantiles(self) -> None:
        train_y = [0] * 90 + [1] * 10
        val_neg = [float(i) for i in range(100)]
        val_pos = [92.0, 96.0, 99.0, 105.0]
        src = compute_source_calibration(train_y, val_neg, val_pos)
        self.assertAlmostEqual(src["prior_shift"], math.log(9.0), places=6)
        self.assertAlmostEqual(calibrated_prob(math.log(9.0), src["prior_shift"]), 0.5, places=6)
        self.assertAlmostEqual(src["source_thresholds"]["balanced_fpr05"], 94.05, places=2)
        self.assertGreater(src["source_thresholds"]["conservative_fpr02"], src["source_thresholds"]["balanced_fpr05"])
        self.assertGreater(src["source_thresholds"]["balanced_fpr05"], src["source_thresholds"]["strict_fpr10"])

    def test_anchor_alignment_shifts_up_only_when_needed(self) -> None:
        src = compute_source_calibration([0] * 80 + [1] * 20, [0.0, 0.5, 1.0, 1.5, 2.0])
        low_anchors = [-1.0, -0.5, 0.0, 0.2, 0.5]
        low_al = align_with_clean_anchors(src, low_anchors)
        self.assertFalse(low_al["shifted_upward"]["balanced_fpr05"])
        self.assertAlmostEqual(
            low_al["aligned_thresholds"]["balanced_fpr05"],
            src["source_thresholds"]["balanced_fpr05"],
            places=6,
        )

        high_anchors = [1.0, 2.0, 3.0, 4.0, 5.0]
        high_al = align_with_clean_anchors(src, high_anchors)
        self.assertTrue(high_al["shifted_upward"]["balanced_fpr05"])
        self.assertLessEqual(high_al["anchor_fpr_after_alignment"]["balanced_fpr05"], 0.21)

    def test_roundtrip_save_load(self) -> None:
        res = CalibrationResult(
            backbone="qwen35",
            checkpoint="rt-qwen35_i101.pt",
            prior_shift=2.1,
            default_profile="balanced_fpr05",
            thresholds={"conservative_fpr02": 3.0, "balanced_fpr05": 2.2, "strict_fpr10": 1.4},
            source_stats={"n_val_qa_neg": 100},
            anchor_stats={"n_anchors": 100},
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cal.json"
            res.save(p)
            loaded = CalibrationResult.load(p)
        cal = ThresholdCalibrator(loaded)
        self.assertFalse(cal.classify(1.9)["flagged"])
        self.assertTrue(cal.classify(2.5)["flagged"])

    def test_builtin_preset_and_anchor_extraction(self) -> None:
        cal = CalibrationResult.builtin("qwen35")
        self.assertEqual(cal.default_profile, "balanced_fpr05")
        self.assertAlmostEqual(cal.default_threshold, 0.279614, places=5)
        self.assertLess(cal.thresholds["strict_fpr10"], cal.thresholds["balanced_fpr05"])
        self.assertLess(cal.thresholds["balanced_fpr05"], cal.thresholds["conservative_fpr02"])

        chunks = [
            {
                "chunk_id": "c0",
                "company": "Acme",
                "text": "[Acme | FY2024 10K | Page 10]\nTotal revenue grew by twelve percent during fiscal year 2024 across all regional retail operations.",
                "body": "Total revenue grew by twelve percent during fiscal year 2024 across all regional retail operations. Operating income also improved steadily across domestic stores throughout the fourth quarter period.",
            }
        ]
        anchors = extract_clean_prose_anchors(chunks, n_anchors=2, seed=42)
        self.assertEqual(len(anchors), 2)
        self.assertTrue(any("Total revenue" in a["sentence"] for a in anchors))


if __name__ == "__main__":
    unittest.main()
