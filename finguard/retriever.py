"""Hybrid BM25 + Word/Char TF-IDF retriever with Reciprocal Rank Fusion for SEC 10-K filings."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

_TOKEN_RE = re.compile(r"[a-z0-9$%]+(?:[.\-][a-z0-9]+)*")
_YEAR_RE = re.compile(r"\b(20\d{2})\b")
_STOPWORDS = frozenset(
    {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of",
        "with", "by", "from", "as", "is", "are", "was", "were", "be", "been", "this",
        "that", "these", "those", "it", "its", "what", "which", "who", "how", "did",
        "does", "do", "based", "using", "give", "answer", "explain", "report", "reported",
    }
)


def _tokenize(text: str) -> list[str]:
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS]


@dataclass
class RetrievedDocument:
    """Single retrieved 10-K chunk returned to generation and UI layers."""

    rank: int
    label: str
    chunk_id: str
    company: str
    doc_name: str
    filing_label: str
    page_num: int
    score: float
    bm25_rank: int
    tfidf_rank: int
    text: str
    body: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "label": self.label,
            "chunk_id": self.chunk_id,
            "company": self.company,
            "doc_name": self.doc_name,
            "filing_label": self.filing_label,
            "page_num": self.page_num,
            "score": round(self.score, 6),
            "bm25_rank": self.bm25_rank,
            "tfidf_rank": self.tfidf_rank,
            "text": self.text,
            "body": self.body,
        }


class _BM25Index:
    """Self-contained Okapi BM25 index requiring zero external dependencies."""

    def __init__(self, docs_tokens: Sequence[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(docs_tokens)
        self.doc_lens = np.array([len(t) for t in docs_tokens], dtype=np.float64)
        self.avg_dl = float(self.doc_lens.mean()) if self.n_docs > 0 else 1.0
        self.tfs: list[Counter[str]] = [Counter(t) for t in docs_tokens]
        df: Counter[str] = Counter()
        for tf in self.tfs:
            for term in tf:
                df[term] += 1
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def scores(self, query_tokens: Sequence[str]) -> np.ndarray:
        out = np.zeros(self.n_docs, dtype=np.float64)
        if not query_tokens or self.n_docs == 0:
            return out
        for term in query_tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx, tf in enumerate(self.tfs):
                f = tf.get(term, 0)
                if f == 0:
                    continue
                denom = f + self.k1 * (1.0 - self.b + self.b * (self.doc_lens[idx] / max(self.avg_dl, 1e-6)))
                out[idx] += idf * (f * (self.k1 + 1.0)) / denom
        return out


class FinancialHybridRetriever:
    """Hybrid BM25 + Word/Char TF-IDF retriever fused with RRF and entity/year alignment."""

    def __init__(
        self,
        chunks: Sequence[dict[str, Any]],
        *,
        rrf_k: int = 60,
        company_boost: float = 0.018,
        year_boost: float = 0.008,
    ) -> None:
        if not chunks:
            raise ValueError("Cannot build retriever from empty chunk list")
        self.chunks = list(chunks)
        self.rrf_k = int(rrf_k)
        self.company_boost = float(company_boost)
        self.year_boost = float(year_boost)

        texts = [str(c.get("text") or c.get("body") or "") for c in self.chunks]
        self._bm25 = _BM25Index([_tokenize(t) for t in texts])

        self._word_vec = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=30000,
            stop_words="english",
        )
        self._word_mat = self._word_vec.fit_transform(texts)

        self._char_vec = TfidfVectorizer(
            lowercase=True,
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            max_features=40000,
        )
        self._char_mat = self._char_vec.fit_transform(texts)

        self._companies_norm = [str(c.get("company") or "").lower().strip() for c in self.chunks]
        self._unique_companies = sorted({c for c in self._companies_norm if c}, key=len, reverse=True)
        self._years_by_chunk = [
            set(
                _YEAR_RE.findall(
                    str(c.get("doc_name") or "").replace("_", " ")
                    + " "
                    + str(c.get("filing_label") or "")
                    + " "
                    + str(c.get("header") or "")
                )
            )
            for c in self.chunks
        ]
        self._body_years_by_chunk = [
            set(_YEAR_RE.findall(str(c.get("body") or "")[:450]))
            for c in self.chunks
        ]

    @classmethod
    def from_jsonl(cls, path: str | Path, **kwargs: Any) -> "FinancialHybridRetriever":
        rows: list[dict[str, Any]] = []
        with Path(path).open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        return cls(rows, **kwargs)

    def _tfidf_scores(self, query: str) -> np.ndarray:
        qw = self._word_vec.transform([query])
        qc = self._char_vec.transform([query])
        sw = (self._word_mat @ qw.T).toarray().reshape(-1)
        sc = (self._char_mat @ qc.T).toarray().reshape(-1)
        return 0.65 * sw + 0.35 * sc

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 3,
        mode: str = "hybrid",
    ) -> list[RetrievedDocument]:
        if mode not in ("hybrid", "bm25", "tfidf"):
            raise ValueError(f"Unknown retrieval mode {mode!r}")
        q_tokens = _tokenize(query)
        bm25_s = self._bm25.scores(q_tokens)
        tfidf_s = self._tfidf_scores(query)

        bm25_order = np.argsort(-bm25_s, kind="mergesort")
        tfidf_order = np.argsort(-tfidf_s, kind="mergesort")
        bm25_ranks = np.empty_like(bm25_order)
        tfidf_ranks = np.empty_like(tfidf_order)
        bm25_ranks[bm25_order] = np.arange(1, len(self.chunks) + 1)
        tfidf_ranks[tfidf_order] = np.arange(1, len(self.chunks) + 1)

        if mode == "bm25":
            final_scores = bm25_s
        elif mode == "tfidf":
            final_scores = tfidf_s
        else:
            final_scores = 1.0 / (self.rrf_k + bm25_ranks) + 1.0 / (self.rrf_k + tfidf_ranks)
            q_low = query.lower()
            matched_companies = [c for c in self._unique_companies if c in q_low]
            query_years = set(_YEAR_RE.findall(query))
            # Handle common ticker/alias mentions in FinanceBench
            if "jpm" in q_low and "jp morgan" in self._unique_companies and "jp morgan" not in matched_companies:
                matched_companies.append("jp morgan")
            if "j&j" in q_low and "johnson & johnson" in self._unique_companies and "johnson & johnson" not in matched_companies:
                matched_companies.append("johnson & johnson")
            if "p&g" in q_low and "procter & gamble" in self._unique_companies and "procter & gamble" not in matched_companies:
                matched_companies.append("procter & gamble")
            # Strip generic suffixes like "corporation" / "inc" for entity matching (e.g., "AES" -> "aes corporation", "AMEX" -> "american express")
            alias_map = {
                "aes": "aes corporation",
                "amex": "american express",
                "jnJ": "johnson & johnson",
                "jnj": "johnson & johnson",
                "pep": "pepsico",
                "msft": "microsoft",
                "amzn": "amazon",
                "nvda": "nvidia",
                "aapl": "apple",
                "mgm": "mgm resorts",
                "ult": "ulta beauty",
                "ulta": "ulta beauty",
                "costco": "costco",
                "activision": "activision blizzard",
                "verizon": "verizon",
                "pfizer": "pfizer",
            }
            for alias, canonical in alias_map.items():
                if re.search(rf"\b{re.escape(alias.lower())}\b", q_low) and canonical in self._unique_companies and canonical not in matched_companies:
                    matched_companies.append(canonical)
            if not matched_companies:
                for comp in self._unique_companies:
                    short_comp = re.sub(r"\s+(corporation|corp|inc|company|co|resorts|international|holdings)\.?$", "", comp).strip()
                    if len(short_comp) >= 3 and re.search(rf"\b{re.escape(short_comp)}\b", q_low):
                        matched_companies.append(comp)
            if matched_companies or query_years:
                bonus = np.zeros(len(self.chunks), dtype=np.float64)
                for idx in range(len(self.chunks)):
                    if matched_companies and any(mc == self._companies_norm[idx] for mc in matched_companies):
                        bonus[idx] += self.company_boost
                    if query_years:
                        if query_years & self._years_by_chunk[idx]:
                            bonus[idx] += self.year_boost
                        elif query_years & self._body_years_by_chunk[idx]:
                            bonus[idx] += self.year_boost * 0.45
                final_scores = final_scores + bonus

        top_indices = np.argsort(-final_scores, kind="mergesort")[: max(int(top_k), 1)]
        results: list[RetrievedDocument] = []
        for rank_i, idx in enumerate(top_indices):
            c = self.chunks[int(idx)]
            label = f"Document {chr(ord('A') + rank_i)}" if rank_i < 26 else f"Document {rank_i + 1}"
            results.append(
                RetrievedDocument(
                    rank=rank_i + 1,
                    label=label,
                    chunk_id=str(c["chunk_id"]),
                    company=str(c.get("company") or ""),
                    doc_name=str(c.get("doc_name") or ""),
                    filing_label=str(c.get("filing_label") or ""),
                    page_num=int(c.get("page_num", -1)),
                    score=float(final_scores[int(idx)]),
                    bm25_rank=int(bm25_ranks[int(idx)]),
                    tfidf_rank=int(tfidf_ranks[int(idx)]),
                    text=str(c.get("text") or c.get("body") or ""),
                    body=str(c.get("body") or c.get("text") or ""),
                )
            )
        return results

    def evaluate_recall(self, eval_queries: Sequence[dict[str, Any]], *, ks: Sequence[int] = (1, 3, 5)) -> dict[str, dict[str, float]]:
        max_k = max(ks)
        report: dict[str, dict[str, float]] = {}
        for mode in ("bm25", "tfidf", "hybrid"):
            hits = {k: 0 for k in ks}
            valid = 0
            for q in eval_queries:
                gold = set(q.get("gold_chunk_ids") or [])
                if not gold:
                    continue
                valid += 1
                docs = self.retrieve(str(q["question"]), top_k=max_k, mode=mode)
                got = [d.chunk_id for d in docs]
                for k in ks:
                    if gold.intersection(got[:k]):
                        hits[k] += 1
            report[mode] = {f"recall@{k}": round(hits[k] / max(valid, 1), 4) for k in ks}
            report[mode]["n_queries"] = valid
        return report


def format_rag_prompt(question: str, docs: Sequence[RetrievedDocument], *, style: str = "analyst_brief") -> str:
    """Format retrieved 10-K excerpts and analyst question into a grounded RAG prompt."""
    doc_block = "\n\n".join(f"{d.label}:\n{d.text}" for d in docs)
    if style == "concise":
        instruction = (
            "Answer the question using only facts explicitly stated in the provided SEC filing excerpts. "
            "Do not invent percentages, dates, contracts, or explanations not present in the excerpts. "
            "Cite supporting excerpts clearly and write 2 to 4 concise sentences."
        )
    else:
        instruction = (
            "You are a financial analyst answering strictly from the provided SEC 10-K filing excerpts. "
            "Write a clear 4 to 6 sentence briefing addressing the question, citing specific figures and drivers stated in the excerpts. "
            "Do not speculate or fabricate any numbers, percentages, or reasons that are absent from the excerpts."
        )
    return f"{instruction}\n\nDocuments:\n{doc_block}\n\nQuestion: {question.strip()}\n\nAnswer:"
