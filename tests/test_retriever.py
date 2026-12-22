"""Unit tests for FinancialHybridRetriever on synthetic and real FinanceBench corpus."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finguard.retriever import FinancialHybridRetriever, format_rag_prompt


class TestHybridRetriever(unittest.TestCase):
    def test_company_and_year_disambiguation(self) -> None:
        chunks = [
            {
                "chunk_id": "c0",
                "company": "Apple",
                "doc_name": "APPLE_2022_10K",
                "filing_label": "FY2022 10K",
                "page_num": 31,
                "body": "Total net sales in FY2022 were $394.3 billion with R&D expenses of $26.3 billion.",
                "text": "[Apple | FY2022 10K | Page 31]\nTotal net sales in FY2022 were $394.3 billion with R&D expenses of $26.3 billion.",
            },
            {
                "chunk_id": "c1",
                "company": "Apple",
                "doc_name": "APPLE_2023_10K",
                "filing_label": "FY2023 10K",
                "page_num": 32,
                "body": "Total net sales in FY2023 were $383.3 billion with R&D expenses of $29.9 billion.",
                "text": "[Apple | FY2023 10K | Page 32]\nTotal net sales in FY2023 were $383.3 billion with R&D expenses of $29.9 billion.",
            },
            {
                "chunk_id": "c2",
                "company": "NVIDIA",
                "doc_name": "NVIDIA_2024_10K",
                "filing_label": "FY2024 10K",
                "page_num": 40,
                "body": "Data Center revenue rose 217% to $47.5 billion in FY2024.",
                "text": "[NVIDIA | FY2024 10K | Page 40]\nData Center revenue rose 217% to $47.5 billion in FY2024.",
            },
        ]
        ret = FinancialHybridRetriever(chunks)
        docs = ret.retrieve("What were Apple R&D expenses in 2023?", top_k=2, mode="hybrid")
        self.assertEqual(docs[0].chunk_id, "c1")
        self.assertEqual(docs[0].label, "Document A")
        self.assertEqual(docs[1].label, "Document B")
        prompt = format_rag_prompt("What were Apple R&D expenses in 2023?", docs)
        self.assertIn("Document A:", prompt)
        self.assertIn("$29.9 billion", prompt)

    def test_real_corpus_hybrid_beats_or_matches_single_retrievers(self) -> None:
        corpus_p = Path(__file__).resolve().parents[1] / "data/corpus_10k.jsonl"
        queries_p = Path(__file__).resolve().parents[1] / "data/eval_queries.jsonl"
        if not corpus_p.is_file() or not queries_p.is_file():
            self.skipTest("FinanceBench corpus not built")
        ret = FinancialHybridRetriever.from_jsonl(corpus_p)
        queries = [json.loads(line) for line in queries_p.read_text(encoding="utf-8").splitlines() if line.strip()]
        report = ret.evaluate_recall(queries, ks=(1, 3, 5))
        self.assertGreaterEqual(report["hybrid"]["recall@3"], report["bm25"]["recall@3"])
        self.assertGreaterEqual(report["hybrid"]["recall@3"], report["tfidf"]["recall@3"])
        self.assertGreaterEqual(report["hybrid"]["recall@5"], 0.75)


if __name__ == "__main__":
    unittest.main()
