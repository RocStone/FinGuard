"""FinGuard: Real-Time Hallucination Detection and Mitigation for Financial RAG."""
from __future__ import annotations

from .calibration import CalibrationResult, ThresholdCalibrator, calibrated_prob, compute_source_calibration
from .retriever import FinancialHybridRetriever, RetrievedDocument
from .splitter import FinancialSentenceTracker, split_financial_sentences

__all__ = [
    "CalibrationResult",
    "FinancialHybridRetriever",
    "FinancialSentenceTracker",
    "RetrievedDocument",
    "ThresholdCalibrator",
    "calibrated_prob",
    "compute_source_calibration",
    "split_financial_sentences",
]
