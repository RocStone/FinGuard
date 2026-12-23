"""Unit tests for the high-level FinGuardPipeline Python SDK."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finguard.calibration import CalibrationResult, ThresholdCalibrator
from finguard.retriever import FinancialHybridRetriever
from finguard.sdk import FinGuardPipeline


class _MockEngine:
    def __init__(self, cal: ThresholdCalibrator) -> None:
        self.calibrator = cal
        self.seen_thresholds: list[float] = []

    def stream_answer(self, prompt: str, *, mode: str = "mitigate", threshold: float | None = None, **kwargs):
        thr = float(self.calibrator.threshold if threshold is None else threshold)
        self.seen_thresholds.append(thr)
        yield {"type": "sentence_scored", "sent_index": 0, "text": "Grounded fact.", "logit": -1.2, "flagged": False}
        yield {
            "type": "done",
            "mode": mode,
            "response_text": "Grounded fact.",
            "sentences": [{"sent_index": 0, "text": "Grounded fact.", "logit": -1.2, "flagged": False}],
            "stats": {"n_sentences": 1, "n_rollbacks": 0, "threshold": thr},
        }

    def verify_external_response(self, prompt: str, response: str, *, threshold: float | None = None):
        thr = float(self.calibrator.threshold if threshold is None else threshold)
        self.seen_thresholds.append(thr)
        return {"sentences": [{"text": response, "logit": -0.5, "flagged": -0.5 >= thr}], "n_flagged": int(-0.5 >= thr), "response_flagged": -0.5 >= thr}


class TestFinGuardSDK(unittest.TestCase):
    def test_ask_batch_verify_batch_and_threshold_override(self) -> None:
        chunks = [
            {
                "chunk_id": "c0",
                "company": "Costco",
                "doc_name": "COSTCO_2021_10K",
                "filing_label": "FY2021 10K",
                "page_num": 37,
                "body": "Total assets at the end of FY2021 were $59,268 million.",
                "text": "[Costco | FY2021 10K | Page 37]\nTotal assets at the end of FY2021 were $59,268 million.",
            }
        ]
        ret = FinancialHybridRetriever(chunks, enable_neural=False)
        cal = CalibrationResult.builtin("qwen35")
        eng = _MockEngine(ThresholdCalibrator(cal))
        pipe = FinGuardPipeline(ret, eng, cal)  # type: ignore[arg-type]

        outs = pipe.ask_batch(["Costco FY21 total assets?", "Costco balance sheet?"], profile="strict_fpr10")
        self.assertEqual(len(outs), 2)
        self.assertAlmostEqual(outs[0]["stats"]["threshold"], cal.thresholds["strict_fpr10"], places=5)

        ver = pipe.verify_batch(
            [{"question": "Costco total assets?", "response": "Total assets were $59,268 million."}],
            threshold=-0.8,
        )
        self.assertEqual(len(ver), 1)
        self.assertTrue(ver[0]["response_flagged"])
        self.assertEqual(eng.seen_thresholds[-1], -0.8)


if __name__ == "__main__":
    unittest.main()
