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
        ret = FinancialHybridRetriever.from_jsonl(corpus_p, enable_neural=False)
        queries = [json.loads(line) for line in queries_p.read_text(encoding="utf-8").splitlines() if line.strip()]
        report = ret.evaluate_recall(queries, ks=(1, 3, 5))
        self.assertGreaterEqual(report["lexical_hybrid"]["recall@3"], report["bm25"]["recall@3"])
        self.assertGreaterEqual(report["lexical_hybrid"]["recall@3"], report["tfidf"]["recall@3"])
        self.assertGreaterEqual(report["lexical_hybrid"]["recall@5"], 0.75)

    def test_two_digit_year_ratio_expansion_and_cover_deboost(self) -> None:
        chunks = [
            {
                "chunk_id": "cover",
                "company": "AMD",
                "doc_name": "AMD_2022_10K",
                "filing_label": "FY2022 10K",
                "page_num": 0,
                "body": "Form 10-K Annual Report pursuant to Section 13. Exact name of registrant AMD. Commission file number 001-07882. FY2022.",
                "text": "[AMD | FY2022 10K | Page 0]\nForm 10-K Annual Report pursuant to Section 13. Exact name of registrant AMD. Commission file number 001-07882. FY2022.",
            },
            {
                "chunk_id": "bs",
                "company": "AMD",
                "doc_name": "AMD_2022_10K",
                "filing_label": "FY2022 10K",
                "page_num": 58,
                "body": "Consolidated Balance Sheet. Current assets: Cash and cash equivalents $4,835 million, marketable securities $1,020 million. Total current liabilities $6,369 million.",
                "text": "[AMD | FY2022 10K | Page 58]\nConsolidated Balance Sheet. Current assets: Cash and cash equivalents $4,835 million, marketable securities $1,020 million. Total current liabilities $6,369 million.",
            },
            {
                "chunk_id": "other1",
                "company": "Boeing",
                "doc_name": "BOEING_2022_10K",
                "filing_label": "FY2022 10K",
                "page_num": 12,
                "body": "Boeing manufactures commercial jetliners and defense aircraft.",
                "text": "[Boeing | FY2022 10K | Page 12]\nBoeing manufactures commercial jetliners and defense aircraft.",
            },
            {
                "chunk_id": "other2",
                "company": "Costco",
                "doc_name": "COSTCO_2021_10K",
                "filing_label": "FY2021 10K",
                "page_num": 37,
                "body": "Costco operates membership warehouses worldwide.",
                "text": "[Costco | FY2021 10K | Page 37]\nCostco operates membership warehouses worldwide.",
            },
        ]
        ret = FinancialHybridRetriever(chunks, enable_neural=False)
        docs = ret.retrieve("What is AMD quick ratio liquidity for FY22?", top_k=None, min_k=2, max_k=4)
        self.assertEqual(docs[0].chunk_id, "bs")
        self.assertGreaterEqual(len(docs), 2)
        self.assertLessEqual(len(docs), 4)


if __name__ == "__main__":
    unittest.main()
