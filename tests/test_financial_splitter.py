"""Unit tests for FinGuard financial sentence splitter and single-decode online tracker."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finguard.splitter import FinancialSentenceTracker, split_financial_sentences


class _CountingPieceTokenizer:
    def __init__(self, pieces: list[str]) -> None:
        self.pieces = pieces
        self.id_to_piece = {i + 1: p for i, p in enumerate(pieces)}
        self.piece_to_id = {p: i + 1 for i, p in enumerate(pieces)}
        self.decode_calls = 0

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        self.decode_calls += 1
        return "".join(self.id_to_piece[int(i)] for i in ids if int(i) in self.id_to_piece)


class TestFinancialSplitter(unittest.TestCase):
    def test_currency_decimals_and_abbreviations_do_not_split(self) -> None:
        text = (
            "In FY2024, NVIDIA Corp. reported Data Center revenue of $47.5 billion, up 217% vs. prior year. "
            "Apple Inc. disclosed Services gross margin of 70.8% in the U.S. segment. "
            "Operating cash flow ratio stood at $0.25 per share."
        )
        sents = split_financial_sentences(text)
        self.assertEqual(len(sents), 3)
        self.assertIn("$47.5 billion", sents[0]["text"])
        self.assertIn("70.8%", sents[1]["text"])
        self.assertIn("$0.25", sents[2]["text"])

    def test_inline_citation_markers_split_cleanly(self) -> None:
        text = "Revenue grew 126% to $60.9 billion.[Doc A] Operating margin reached 54.1%.[Doc B] Guidance remained unchanged.[1]"
        sents = split_financial_sentences(text)
        self.assertEqual(len(sents), 3)
        self.assertTrue(sents[0]["text"].endswith(".[Doc A]"))
        self.assertTrue(sents[1]["text"].endswith(".[Doc B]"))
        self.assertTrue(sents[2]["text"].endswith(".[1]"))

    def test_single_decode_per_step_and_snapshot_restore(self) -> None:
        pieces = ["Revenue", " reached", " $60.9", " billion.", " Margin", " rose", " to", " 72.7%."]
        tok = _CountingPieceTokenizer(pieces)
        tracker = FinancialSentenceTracker(tok)
        ids = [tok.piece_to_id[p] for p in pieces]

        snap_after_first = None
        for idx, tid in enumerate(ids):
            _, _, newly = tracker.step_peek(tid)
            tracker.commit_token(tid)
            if newly:
                snap_after_first = tracker.snapshot_state()
        tail = tracker.finish()
        self.assertEqual(len(tracker.confirmed), 2)
        self.assertEqual(len(tail), 1)
        # Exactly one decode per step_peek; commit_token reuses cached decoded prefix
        self.assertEqual(tok.decode_calls, len(ids))

        # Restore back to end of sentence 1
        assert snap_after_first is not None
        tracker.restore_state(snap_after_first)
        self.assertEqual(len(tracker.confirmed), 1)
        self.assertEqual(tracker.confirmed[0]["text"], "Revenue reached $60.9 billion.")


if __name__ == "__main__":
    unittest.main()
