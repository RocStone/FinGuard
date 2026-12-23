"""Three-stage Financial Hybrid + Neural Reranker + Adaptive Multi-Chunk Retriever.

Stage 1 (Financial Query Parsing & Expansion):
    Extracts 4-digit years, 2-digit fiscal years (FY22, Q2'23), and year ranges, expands common
    financial ratios/metrics to canonical SEC GAAP statement titles, and de-boosts cover-page
    boilerplate unless the question explicitly asks for filing metadata.

Stage 2 (Tri-Modal Reciprocal Rank Fusion):
    Fuses Okapi BM25, word/char TF-IDF, and optional dense bi-encoder retrieval
    (BAAI/bge-base-en-v1.5, cached locally on disk) with company, alias, and fiscal-year alignment.

Stage 3 (Cross-Encoder Reranking & Adaptive Top-K):
    Optionally reranks Top-24 candidates with BAAI/bge-reranker-base on CPU (0 MB GPU VRAM) and
    selects 3 to 10 relevant chunks dynamically while respecting a prompt word budget.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

DEFAULT_EMBED_MODEL = "BAAI/bge-base-en-v1.5"
DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-base"
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_TOKEN_RE = re.compile(r"[a-z0-9$%]+(?:[.\-][a-z0-9]+)*")
_YEAR4_RE = re.compile(r"\b(20\d{2})\b")
_FY2_RE = re.compile(r"\bfy\s*'?(\d{2})\b", flags=re.IGNORECASE)
_Q2_RE = re.compile(r"\b[1-4]q\s*'?(\d{2})\b", flags=re.IGNORECASE)
_QWORD2_RE = re.compile(r"\bq[1-4]\s*(?:of\s*)?(?:fy\s*)?'?(\d{2})\b", flags=re.IGNORECASE)
_RANGE4_RE = re.compile(r"\b(20\d{2})\s*[-–to]+\s*(?:fy\s*)?(20\d{2})\b", flags=re.IGNORECASE)

_STOPWORDS = frozenset(
    {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of",
        "with", "by", "from", "as", "is", "are", "was", "were", "be", "been", "this",
        "that", "these", "those", "it", "its", "what", "which", "who", "how", "did",
        "does", "do", "based", "using", "give", "answer", "explain", "report", "reported",
    }
)

_FINANCIAL_EXPANSIONS: tuple[tuple[str, str], ...] = (
    ("quick ratio", "consolidated balance sheet current assets cash and cash equivalents marketable securities accounts receivable total current liabilities"),
    ("current ratio", "consolidated balance sheet total current assets total current liabilities"),
    ("liquidity", "consolidated balance sheet current assets cash equivalents marketable securities current liabilities"),
    ("working capital", "consolidated balance sheet total current assets total current liabilities"),
    ("gross margin", "consolidated statements of operations income net sales revenue cost of sales cost of goods sold gross profit"),
    ("operating margin", "consolidated statements of operations income net sales revenue operating income loss"),
    ("net margin", "consolidated statements of operations income net sales revenue net income"),
    ("capital-intensive", "consolidated balance sheet statement of cash flows capital expenditures purchases of property plant and equipment total assets net income"),
    ("capital intensive", "consolidated balance sheet statement of cash flows capital expenditures purchases of property plant and equipment total assets net income"),
    ("capex", "statement of cash flows purchases of property plant and equipment capital expenditures"),
    ("capital expenditure", "statement of cash flows purchases of property plant and equipment capital expenditures"),
    ("ebitda", "consolidated statement of operations income operating income depreciation and amortization cash flows"),
    ("free cash flow", "consolidated statement of cash flows operating activities capital expenditures property plant equipment"),
    ("inventories", "consolidated balance sheet merchandise inventories"),
    ("inventory", "consolidated balance sheet merchandise inventories"),
    ("pp&e", "consolidated balance sheet property plant and equipment net accumulated depreciation"),
    ("ppne", "consolidated balance sheet property plant and equipment net accumulated depreciation"),
    ("return on assets", "consolidated balance sheet total assets statement of income net income"),
    ("roa", "consolidated balance sheet total assets statement of income net income"),
    ("interest coverage", "consolidated statements of operations operating income interest expense"),
    ("cash & cash equivalents", "consolidated balance sheet cash and cash equivalents"),
    ("dividend", "consolidated statement of cash flows dividends paid"),
    ("operating cash flow", "consolidated statement of cash flows operating activities net cash provided"),
    ("effective tax rate", "provision for income taxes income before income taxes effective tax rate"),
    ("debt", "consolidated balance sheet long-term debt short-term borrowings current portion"),
    ("sg&a", "consolidated statement of income selling general and administrative expenses"),
    ("cyclical", "risk factors airlines commercial cyclical market conditions"),
    ("cyclicality", "risk factors airlines commercial cyclical market conditions"),
)

_COVER_BOILERPLATE_MARKERS: tuple[str, ...] = (
    "exact name of registrant",
    "commission file number",
    "annual report pursuant to section 13",
    "transition report pursuant to section 13",
    "i.r.s. employer identification",
    "large accelerated filer",
    "indicate by check mark whether the registrant",
    "address of principal executive offices",
)

_METADATA_QUERY_MARKERS: tuple[str, ...] = (
    "address", "registrant", "commission file", "irs", "employer identification",
    "accelerated filer", "zip code", "headquarters", "phone number", "cover page",
)

_ALIAS_MAP: dict[str, str] = {
    "aes": "aes corporation",
    "amex": "american express",
    "jnj": "johnson & johnson",
    "j&j": "johnson & johnson",
    "p&g": "procter & gamble",
    "jpm": "jp morgan",
    "pep": "pepsico",
    "msft": "microsoft",
    "amzn": "amazon",
    "nvda": "nvidia",
    "aapl": "apple",
    "mgm": "mgm resorts",
    "ulta": "ulta beauty",
    "ult": "ulta beauty",
    "costco": "costco",
    "activision": "activision blizzard",
    "verizon": "verizon",
    "pfizer": "pfizer",
    "bby": "best buy",
    "mmm": "3m",
    "ko": "coca-cola",
    "coke": "coca-cola",
    "ba": "boeing",
    "pypl": "paypal",
    "sq": "block",
    "square": "block",
    "adbe": "adobe",
    "gis": "general mills",
    "fl": "foot locker",
    "glw": "corning",
}


def _tokenize(text: str) -> list[str]:
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS]


def _extract_query_years(query: str) -> set[str]:
    years = set(_YEAR4_RE.findall(query))
    for rx in (_FY2_RE, _Q2_RE, _QWORD2_RE):
        for m in rx.findall(query):
            years.add(f"20{m}")
    for y1_s, y2_s in _RANGE4_RE.findall(query):
        y1, y2 = int(y1_s), int(y2_s)
        if 2000 <= y1 <= y2 <= 2035 and (y2 - y1) <= 6:
            for y in range(y1, y2 + 1):
                years.add(str(y))
    return years


def _expand_financial_query(query: str) -> str:
    q_low = query.lower()
    extras: list[str] = []
    for key, expansion in _FINANCIAL_EXPANSIONS:
        if key in q_low:
            extras.append(expansion)
    if not extras:
        return query
    return f"{query} " + " ".join(extras)


def _is_cover_boilerplate(chunk: dict[str, Any]) -> bool:
    page_num = int(chunk.get("page_num", -1))
    body_low = str(chunk.get("body") or chunk.get("text") or "").lower()
    if page_num == 0 and any(m in body_low for m in ("form 10-k", "form 10-q", "registrant", "commission file")):
        return True
    hits = sum(1 for m in _COVER_BOILERPLATE_MARKERS if m in body_low)
    return hits >= 2


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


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
    dense_rank: int | None = None
    rerank_score: float | None = None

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
            "dense_rank": self.dense_rank,
            "rerank_score": None if self.rerank_score is None else round(self.rerank_score, 6),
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


def _hf_model_cached(model_id: str) -> bool:
    hf_home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache/huggingface"))
    slug = "models--" + model_id.replace("/", "--")
    snaps = hf_home / "hub" / slug / "snapshots"
    if not snaps.is_dir():
        return False
    return any(snaps.iterdir())


class _NeuralRetrieverBackend:
    """CPU-friendly BGE bi-encoder + cross-encoder reranker (0 MB GPU VRAM by default)."""

    def __init__(
        self,
        texts: Sequence[str],
        *,
        embed_model_id: str = DEFAULT_EMBED_MODEL,
        rerank_model_id: str = DEFAULT_RERANK_MODEL,
        device: str = "cpu",
        cache_path: Path | None = None,
        local_files_only: bool = True,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = torch.device(device)
        self.embed_model_id = embed_model_id
        self.rerank_model_id = rerank_model_id

        self.emb_tok = AutoTokenizer.from_pretrained(embed_model_id, local_files_only=local_files_only)
        self.emb_model = AutoModel.from_pretrained(embed_model_id, local_files_only=local_files_only).to(self.device).eval()

        self.rr_tok = AutoTokenizer.from_pretrained(rerank_model_id, local_files_only=local_files_only)
        self.rr_model = AutoModelForSequenceClassification.from_pretrained(
            rerank_model_id, local_files_only=local_files_only
        ).to(self.device).eval()

        self.doc_embs = self._load_or_encode_docs(texts, cache_path)

    def _encode_texts(self, texts: Sequence[str], batch_size: int = 24) -> np.ndarray:
        torch = self.torch
        parts: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = list(texts[start : start + batch_size])
                enc = self.emb_tok(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(self.device)
                out = self.emb_model(**enc)
                cls = out.last_hidden_state[:, 0]
                cls = torch.nn.functional.normalize(cls.float(), p=2, dim=-1)
                parts.append(cls.cpu().numpy().astype(np.float32))
        return np.vstack(parts) if parts else np.zeros((0, 768), dtype=np.float32)

    def _load_or_encode_docs(self, texts: Sequence[str], cache_path: Path | None) -> np.ndarray:
        if cache_path is not None and cache_path.is_file():
            try:
                loaded = np.load(cache_path)
                arr = loaded["embeddings"]
                if arr.shape[0] == len(texts):
                    return arr.astype(np.float32)
            except Exception:
                pass
        embs = self._encode_texts([t[:2400] for t in texts], batch_size=24)
        if cache_path is not None:
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(cache_path, embeddings=embs)
            except Exception:
                pass
        return embs

    def dense_scores(self, query: str) -> np.ndarray:
        q_emb = self._encode_texts([_BGE_QUERY_PREFIX + query], batch_size=1)[0]
        return (self.doc_embs @ q_emb).astype(np.float64)

    def rerank(self, query: str, candidate_texts: Sequence[str]) -> list[float]:
        if not candidate_texts:
            return []
        torch = self.torch
        pairs = [(query, t[:1800]) for t in candidate_texts]
        logits_all: list[float] = []
        with torch.no_grad():
            for start in range(0, len(pairs), 16):
                batch = pairs[start : start + 16]
                enc = self.rr_tok(
                    [p[0] for p in batch],
                    [p[1] for p in batch],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.rr_model(**enc).logits.squeeze(-1).float().cpu().tolist()
                if isinstance(logits, float):
                    logits = [logits]
                logits_all.extend(float(x) for x in logits)
        return logits_all


class FinancialHybridRetriever:
    """Three-stage BM25 + TF-IDF + BGE Dense RRF + Cross-Encoder Reranker with adaptive Top-K."""

    def __init__(
        self,
        chunks: Sequence[dict[str, Any]],
        *,
        rrf_k: int = 60,
        company_boost: float = 0.024,
        year_boost: float = 0.011,
        cover_penalty: float = 0.015,
        rerank_candidates: int = 24,
        enable_neural: bool | None = None,
        embed_model_id: str = DEFAULT_EMBED_MODEL,
        rerank_model_id: str = DEFAULT_RERANK_MODEL,
        retriever_device: str = "cpu",
        cache_dir: Path | None = None,
        local_files_only: bool = True,
    ) -> None:
        if not chunks:
            raise ValueError("Cannot build retriever from empty chunk list")
        self.chunks = list(chunks)
        self.rrf_k = int(rrf_k)
        self.company_boost = float(company_boost)
        self.year_boost = float(year_boost)
        self.cover_penalty = float(cover_penalty)
        self.rerank_candidates = max(int(rerank_candidates), 6)

        self._texts = [str(c.get("text") or c.get("body") or "") for c in self.chunks]
        self._word_counts = [len(str(c.get("body") or c.get("text") or "").split()) for c in self.chunks]
        self._is_cover = [_is_cover_boilerplate(c) for c in self.chunks]
        self._bm25 = _BM25Index([_tokenize(t) for t in self._texts])

        self._word_vec = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=30000,
            stop_words="english",
        )
        self._word_mat = self._word_vec.fit_transform(self._texts)

        self._char_vec = TfidfVectorizer(
            lowercase=True,
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            max_features=40000,
        )
        self._char_mat = self._char_vec.fit_transform(self._texts)

        self._companies_norm = [str(c.get("company") or "").lower().strip() for c in self.chunks]
        self._unique_companies = sorted({c for c in self._companies_norm if c}, key=len, reverse=True)
        self._years_by_chunk = [
            set(
                _YEAR4_RE.findall(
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
            set(_YEAR4_RE.findall(str(c.get("body") or "")[:450]))
            for c in self.chunks
        ]

        # Decide whether to enable neural BGE bi-encoder + reranker
        if enable_neural is None:
            auto_ok = (
                len(self.chunks) >= 10
                and _hf_model_cached(embed_model_id)
                and _hf_model_cached(rerank_model_id)
            )
            use_neural = auto_ok
        else:
            use_neural = bool(enable_neural)

        self._neural: _NeuralRetrieverBackend | None = None
        if use_neural:
            digest = hashlib.sha1("\n".join(self._texts).encode("utf-8")).hexdigest()[:12]
            cache_path = (cache_dir / f".bge_cache_{digest}.npz") if cache_dir is not None else None
            self._neural = _NeuralRetrieverBackend(
                self._texts,
                embed_model_id=embed_model_id,
                rerank_model_id=rerank_model_id,
                device=retriever_device,
                cache_path=cache_path,
                local_files_only=local_files_only,
            )

    @property
    def neural_enabled(self) -> bool:
        return self._neural is not None

    @classmethod
    def from_jsonl(cls, path: str | Path, **kwargs: Any) -> "FinancialHybridRetriever":
        p = Path(path).resolve()
        rows: list[dict[str, Any]] = []
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        kwargs.setdefault("cache_dir", p.parent)
        return cls(rows, **kwargs)

    def _tfidf_scores(self, query: str) -> np.ndarray:
        qw = self._word_vec.transform([query])
        qc = self._char_vec.transform([query])
        sw = (self._word_mat @ qw.T).toarray().reshape(-1)
        sc = (self._char_mat @ qc.T).toarray().reshape(-1)
        return 0.65 * sw + 0.35 * sc

    def _match_companies(self, q_low: str) -> list[str]:
        matched = [c for c in self._unique_companies if c in q_low]
        for alias, canonical in _ALIAS_MAP.items():
            if (
                re.search(rf"\b{re.escape(alias)}\b", q_low)
                and canonical in self._unique_companies
                and canonical not in matched
            ):
                matched.append(canonical)
        if not matched:
            for comp in self._unique_companies:
                short_comp = re.sub(
                    r"\s+(corporation|corp|inc|company|co|resorts|international|holdings)\.?$",
                    "",
                    comp,
                ).strip()
                if len(short_comp) >= 3 and re.search(rf"\b{re.escape(short_comp)}\b", q_low):
                    matched.append(comp)
        return matched

    def _metadata_adjustment(self, query: str) -> tuple[np.ndarray, list[str], set[str], bool]:
        q_low = query.lower()
        matched_companies = self._match_companies(q_low)
        query_years = _extract_query_years(query)
        wants_metadata = any(m in q_low for m in _METADATA_QUERY_MARKERS)

        bonus = np.zeros(len(self.chunks), dtype=np.float64)
        for idx in range(len(self.chunks)):
            if matched_companies and any(mc == self._companies_norm[idx] for mc in matched_companies):
                bonus[idx] += self.company_boost
            if query_years:
                if query_years & self._years_by_chunk[idx]:
                    bonus[idx] += self.year_boost
                elif query_years & self._body_years_by_chunk[idx]:
                    bonus[idx] += self.year_boost * 0.45
            if not wants_metadata and self._is_cover[idx]:
                bonus[idx] -= self.cover_penalty
        return bonus, matched_companies, query_years, wants_metadata

    def _ranks_from_scores(self, scores: np.ndarray) -> np.ndarray:
        order = np.argsort(-scores, kind="mergesort")
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, len(self.chunks) + 1)
        return ranks

    def _select_adaptive_indices(
        self,
        ordered_indices: Sequence[int],
        rerank_probs: dict[int, float] | None,
        score_vec: np.ndarray,
        *,
        min_k: int,
        max_k: int,
        max_words: int,
    ) -> list[int]:
        if not ordered_indices:
            return []
        min_k = max(1, min(int(min_k), len(ordered_indices)))
        max_k = max(min_k, min(int(max_k), len(ordered_indices)))
        picked: list[int] = []
        used_words = 0

        top1 = ordered_indices[0]
        top1_rr = rerank_probs.get(top1, 0.0) if rerank_probs is not None else 0.0
        top1_doc = str(self.chunks[top1].get("doc_name") or "")
        top1_s = float(score_vec[top1])

        for pos, idx in enumerate(ordered_indices[:max_k]):
            w = self._word_counts[idx]
            if pos < min_k:
                picked.append(idx)
                used_words += w
                continue
            if used_words + w > max_words:
                break
            if rerank_probs is not None:
                p = rerank_probs.get(idx, 0.0)
                same_doc = bool(top1_doc) and str(self.chunks[idx].get("doc_name") or "") == top1_doc
                if (
                    p >= 0.025
                    or (p >= 0.005 and top1_rr > 0.0 and p >= 0.18 * top1_rr)
                    or (same_doc and p >= 0.003)
                ):
                    picked.append(idx)
                    used_words += w
            else:
                if top1_s > 0.0 and float(score_vec[idx]) >= 0.68 * top1_s:
                    picked.append(idx)
                    used_words += w
        return picked

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        mode: str = "hybrid",
        min_k: int = 3,
        max_k: int = 10,
        max_words: int = 2600,
    ) -> list[RetrievedDocument]:
        if mode not in ("hybrid", "lexical_hybrid", "bm25", "tfidf"):
            raise ValueError(f"Unknown retrieval mode {mode!r}")

        expanded = _expand_financial_query(query)
        bm25_s = self._bm25.scores(_tokenize(expanded))
        tfidf_s = self._tfidf_scores(expanded)
        bm25_ranks = self._ranks_from_scores(bm25_s)
        tfidf_ranks = self._ranks_from_scores(tfidf_s)

        dense_ranks: np.ndarray | None = None
        rerank_probs: dict[int, float] | None = None

        if mode == "bm25":
            final_scores = bm25_s
        elif mode == "tfidf":
            final_scores = tfidf_s
        else:
            use_neural = mode == "hybrid" and self._neural is not None
            fused = 1.0 / (self.rrf_k + bm25_ranks) + 1.0 / (self.rrf_k + tfidf_ranks)
            if use_neural and self._neural is not None:
                dense_s = self._neural.dense_scores(query)
                dense_ranks = self._ranks_from_scores(dense_s)
                fused = fused + 1.25 / (self.rrf_k + dense_ranks)

            bonus, matched_companies, query_years, wants_metadata = self._metadata_adjustment(query)
            stage1_scores = fused + bonus
            final_scores = stage1_scores

            if use_neural and self._neural is not None:
                n_cand = min(self.rerank_candidates, len(self.chunks))
                cand_idxs = [int(i) for i in np.argsort(-stage1_scores, kind="mergesort")[:n_cand]]
                # Ensure top matching-company + matching-year chunks enter rerank pool
                if matched_companies:
                    extra = [
                        i
                        for i in np.argsort(-stage1_scores, kind="mergesort")
                        if self._companies_norm[int(i)] in matched_companies
                        and (not query_years or bool(query_years & self._years_by_chunk[int(i)]))
                    ]
                    for ei in extra[:10]:
                        if int(ei) not in cand_idxs:
                            cand_idxs.append(int(ei))
                cand_texts = [self._texts[i] for i in cand_idxs]
                rr_logits = self._neural.rerank(query, cand_texts)
                rerank_probs = {}
                rr_combined: dict[int, float] = {}
                for i, lg in zip(cand_idxs, rr_logits):
                    prob = _sigmoid(lg)
                    rerank_probs[i] = prob
                    # Combine cross-encoder probability with soft metadata alignment and boilerplate penalty
                    meta_tie = 0.0
                    if matched_companies and self._companies_norm[i] in matched_companies:
                        meta_tie += 0.28
                    if query_years:
                        if query_years & self._years_by_chunk[i]:
                            meta_tie += 0.16
                        elif query_years & self._body_years_by_chunk[i]:
                            meta_tie += 0.06
                    if not wants_metadata and self._is_cover[i]:
                        meta_tie -= 0.40
                    # Add tiny stage-1 RRF tiebreaker
                    rr_combined[i] = prob + meta_tie + 1.5 * float(stage1_scores[i])
                final_scores = np.full(len(self.chunks), -1e9, dtype=np.float64)
                for i, val in rr_combined.items():
                    final_scores[i] = val

        ordered = [int(i) for i in np.argsort(-final_scores, kind="mergesort")]
        if top_k is None:
            picked = self._select_adaptive_indices(
                ordered,
                rerank_probs,
                final_scores,
                min_k=min_k,
                max_k=max_k,
                max_words=max_words,
            )
        else:
            picked = ordered[: max(int(top_k), 1)]

        results: list[RetrievedDocument] = []
        for rank_i, idx in enumerate(picked):
            c = self.chunks[idx]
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
                    score=float(final_scores[idx]),
                    bm25_rank=int(bm25_ranks[idx]),
                    tfidf_rank=int(tfidf_ranks[idx]),
                    dense_rank=None if dense_ranks is None else int(dense_ranks[idx]),
                    rerank_score=None if rerank_probs is None else float(rerank_probs.get(idx, 0.0)),
                    text=self._texts[idx],
                    body=str(c.get("body") or self._texts[idx]),
                )
            )
        return results

    def evaluate_recall(
        self,
        eval_queries: Sequence[dict[str, Any]],
        *,
        ks: Sequence[int] = (1, 3, 5, 8, 10),
        min_k: int = 3,
        max_k: int = 10,
        max_words: int = 2600,
    ) -> dict[str, dict[str, float]]:
        max_req_k = max(ks)
        modes = ["bm25", "tfidf", "lexical_hybrid", "hybrid"] if self._neural is not None else ["bm25", "tfidf", "lexical_hybrid"]
        report: dict[str, dict[str, float]] = {}
        cached_hybrid_docs: list[tuple[set[str], list[RetrievedDocument]]] = []

        for mode in modes:
            hits = {k: 0 for k in ks}
            all_hits = {k: 0 for k in ks}
            valid = 0
            for q in eval_queries:
                gold = set(q.get("gold_chunk_ids") or [])
                if not gold:
                    continue
                valid += 1
                docs = self.retrieve(str(q["question"]), top_k=max_req_k, mode=mode)
                if mode == "hybrid":
                    cached_hybrid_docs.append((gold, docs))
                got = [d.chunk_id for d in docs]
                for k in ks:
                    s_got = set(got[:k])
                    if gold & s_got:
                        hits[k] += 1
                    if gold <= s_got:
                        all_hits[k] += 1
            entry: dict[str, float] = {f"recall@{k}": round(hits[k] / max(valid, 1), 4) for k in ks}
            entry.update({f"all_gold@{k}": round(all_hits[k] / max(valid, 1), 4) for k in ks})
            entry["n_queries"] = valid
            report[mode] = entry

        if self._neural is not None and cached_hybrid_docs:
            ad_any = 0
            ad_all = 0
            ad_ks: list[int] = []
            valid = len(cached_hybrid_docs)
            for gold, docs_all in cached_hybrid_docs:
                docs_full = docs_all[:max_k]
                # Apply the adaptive rule directly on the ranked top-max_k list to avoid a duplicate rerank pass.
                picked = []
                used_words = 0
                top1_rr = docs_full[0].rerank_score or 0.0 if docs_full else 0.0
                top1_doc = docs_full[0].doc_name if docs_full else ""
                for pos, d in enumerate(docs_full):
                    w = len(d.body.split())
                    if pos < min_k:
                        picked.append(d)
                        used_words += w
                        continue
                    if used_words + w > max_words:
                        break
                    p = d.rerank_score or 0.0
                    same_doc = bool(top1_doc) and d.doc_name == top1_doc
                    if (
                        p >= 0.025
                        or (p >= 0.005 and top1_rr > 0.0 and p >= 0.18 * top1_rr)
                        or (same_doc and p >= 0.003)
                    ):
                        picked.append(d)
                        used_words += w
                s_got = {d.chunk_id for d in picked}
                ad_ks.append(len(picked))
                if gold & s_got:
                    ad_any += 1
                if gold <= s_got:
                    ad_all += 1
            report["hybrid_adaptive"] = {
                "any_gold_recall": round(ad_any / max(valid, 1), 4),
                "all_gold_recall": round(ad_all / max(valid, 1), 4),
                "mean_k": round(sum(ad_ks) / max(len(ad_ks), 1), 2),
                "min_k": min_k,
                "max_k": max_k,
                "n_queries": valid,
            }
        return report


def format_rag_prompt(question: str, docs: Sequence[RetrievedDocument], *, style: str = "analyst_brief") -> str:
    """Format retrieved 10-K excerpts and analyst question into a grounded RAG prompt."""
    doc_block = "\n\n".join(f"{d.label}:\n{d.text}" for d in docs)
    if style == "concise":
        instruction = (
            "Answer the question using only facts explicitly stated in the provided SEC filing excerpts. "
            "Always write complete English sentences rather than standalone numbers. "
            "Do not invent percentages, dates, contracts, or explanations not present in the excerpts. "
            "Cite supporting excerpts clearly and write 2 to 4 concise sentences."
        )
    else:
        instruction = (
            "You are a financial analyst answering strictly from the provided SEC filing excerpts. "
            "Always write complete English sentences rather than standalone numbers. "
            "Write a clear 4 to 6 sentence briefing addressing the question, citing specific figures and drivers stated in the excerpts. "
            "Do not speculate or fabricate any numbers, percentages, or reasons that are absent from the excerpts."
        )
    return f"{instruction}\n\nDocuments:\n{doc_block}\n\nQuestion: {question.strip()}\n\nAnswer:"
