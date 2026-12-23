"""FinGuard: Real-Time Hallucination Detection and Mitigation for Financial RAG."""
from __future__ import annotations

from .calibration import (
    BUILTIN_PRESETS,
    CalibrationResult,
    ThresholdCalibrator,
    calibrate_corpus_method_a,
    calibrated_prob,
    compute_source_calibration,
)
from .retriever import FinancialHybridRetriever, RetrievedDocument
from .sdk import FinGuardPipeline
from .splitter import FinancialSentenceTracker, split_financial_sentences

__all__ = [
    "BUILTIN_PRESETS",
    "CalibrationResult",
    "FinGuardPipeline",
    "FinancialHybridRetriever",
    "FinancialSentenceTracker",
    "RetrievedDocument",
    "ThresholdCalibrator",
    "calibrate_corpus_method_a",
    "calibrated_prob",
    "compute_source_calibration",
    "split_financial_sentences",
]
