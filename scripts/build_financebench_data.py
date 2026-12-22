#!/usr/bin/env python3
"""Build real SEC 10-K retrieval corpus, eval queries, and clean anchor sentences from PatronusAI/financebench.

Runs strictly on CPU. Outputs:
- data/corpus_10k.jsonl          Structured 160-260 word chunks with [Company | Filing | Page] headers
- data/eval_queries.jsonl        150 real FinanceBench analyst questions + gold answers + gold chunk IDs
- data/clean_10k_anchors.jsonl   100 clean factual sentences copied verbatim from 10-K chunks for label-free threshold alignment
- data/halubench_finance.jsonl   FinanceBench subset extracted from local PatronusAI/HaluBench parquet (if present)
- data/dataset_summary.json      Counts and retrieval corpus metadata
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
from pathlib import Path
from typing import Any

from datasets import load_dataset


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _format_filing_label(doc_name: str) -> str:
    m = re.match(r"^([A-Za-z0-9]+)_(\d{4})_(10K|10Q|8K|EARNINGS)", doc_name, flags=re.IGNORECASE)
    if m:
        return f"FY{m.group(2)} {m.group(3).upper()}"
    return doc_name.replace("_", " ")


def _chunk_page_text(text: str, *, target_words: int = 210, min_words: int = 120, max_words: int = 280) -> list[str]:
    text = _clean_text(text)
    if not text:
        return []
    words = text.split()
    if len(words) <= max_words:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    cur_parts: list[str] = []
    cur_words = 0

    for para in paragraphs:
        p_words = para.split()
        if len(p_words) > max_words:
            if cur_parts:
                chunks.append("\n\n".join(cur_parts))
                cur_parts = []
                cur_words = 0
            start = 0
            while start < len(p_words):
                end = min(start + target_words, len(p_words))
                if len(p_words) - end < min_words // 2:
                    end = len(p_words)
                chunks.append(" ".join(p_words[start:end]))
                if end >= len(p_words):
                    break
                start = max(end - 25, start + 1)
            continue

        if cur_parts and cur_words + len(p_words) > max_words:
            chunks.append("\n\n".join(cur_parts))
            cur_parts = [para]
            cur_words = len(p_words)
        else:
            cur_parts.append(para)
            cur_words += len(p_words)
            if cur_words >= target_words:
                chunks.append("\n\n".join(cur_parts))
                cur_parts = []
                cur_words = 0

    if cur_parts:
        joined = "\n\n".join(cur_parts)
        if chunks and cur_words < min_words // 2:
            chunks[-1] = chunks[-1] + "\n\n" + joined
        else:
            chunks.append(joined)
    return chunks


def _extract_clean_prose_sentences(chunk_body: str) -> list[str]:
    flat = re.sub(r"\s+", " ", chunk_body).strip()
    raw_sents = re.split(r"(?<=[.!?])\s+(?=[A-Z])", flat)
    good: list[str] = []
    for s in raw_sents:
        s = s.strip()
        words = s.split()
        if not (10 <= len(words) <= 40):
            continue
        if not s.endswith("."):
            continue
        if s[0] not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            continue
        alpha_chars = sum(ch.isalpha() for ch in s)
        digit_chars = sum(ch.isdigit() for ch in s)
        if alpha_chars < 40 or (digit_chars / max(len(s), 1)) > 0.25:
            continue
        bad_markers = ("table of contents", "page ", "see note", "item 8.", "signature", "form 10-k")
        if any(m in s.lower() for m in bad_markers):
            continue
        if s.count("$") > 5 or s.count("|") > 0:
            continue
        if not re.search(r"\b(is|are|was|were|increased|decreased|grew|declined|reported|reached|represented|had|has|have|totaled|rose|fell|includes|included|reflects|reflecting)\b", s, flags=re.IGNORECASE):
            continue
        good.append(s)
    return good


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _export_halubench_finance(out_path: Path) -> int:
    hf_home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache/huggingface"))
    pattern = str(hf_home / "hub/datasets--PatronusAI--HaluBench/snapshots/*/data/*.parquet")
    matches = sorted(glob.glob(pattern))
    if not matches:
        return 0
    import pyarrow.parquet as pq

    table = pq.read_table(matches[-1])
    rows = []
    for rec in table.to_pylist():
        if rec.get("source_ds") != "FinanceBench":
            continue
        label_raw = str(rec.get("label", "")).strip().upper()
        if label_raw not in ("PASS", "FAIL"):
            continue
        rows.append(
            {
                "id": str(rec.get("id", "")),
                "passage": str(rec.get("passage", "")),
                "question": str(rec.get("question", "")),
                "answer": str(rec.get("answer", "")),
                "label": 1 if label_raw == "FAIL" else 0,
                "label_raw": label_raw,
            }
        )
    _write_jsonl(out_path, rows)
    return len(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build FinanceBench 10-K corpus, eval queries, and clean anchor sentences.")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    ap.add_argument("--n-anchors", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("PatronusAI/financebench", split="train")
    print(f"Loaded PatronusAI/financebench: {len(ds)} rows")

    seen_page_keys: dict[tuple[str, str, int, str], list[str]] = {}
    corpus_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    chunk_idx = 0
    for row_idx, rec in enumerate(ds):
        company = str(rec.get("company") or "").strip()
        doc_name = str(rec.get("doc_name") or "").strip()
        question = str(rec.get("question") or "").strip()
        answer = str(rec.get("answer") or "").strip()
        q_type = str(rec.get("question_type") or "general").strip()
        q_id = str(rec.get("financebench_id") or f"fb_{row_idx:04d}")
        evidences = rec.get("evidence") or []

        gold_chunk_ids: list[str] = []
        gold_texts: list[str] = []
        filing_label = _format_filing_label(doc_name)

        for ev in evidences:
            page_text = _clean_text(str(ev.get("evidence_text_full_page") or ev.get("evidence_text") or ""))
            ev_snippet = _clean_text(str(ev.get("evidence_text") or ""))
            if ev_snippet:
                gold_texts.append(ev_snippet)
            if not page_text:
                continue
            page_num = int(ev.get("evidence_page_num") if ev.get("evidence_page_num") is not None else -1)
            norm_key = (company, doc_name, page_num, page_text[:240])
            if norm_key in seen_page_keys:
                cids = seen_page_keys[norm_key]
            else:
                pieces = _chunk_page_text(page_text)
                cids = []
                for pi, piece in enumerate(pieces):
                    cid = f"chk_{chunk_idx:04d}"
                    chunk_idx += 1
                    header = f"[{company} | {filing_label} | Page {page_num}]" if page_num >= 0 else f"[{company} | {filing_label}]"
                    corpus_rows.append(
                        {
                            "chunk_id": cid,
                            "company": company,
                            "doc_name": doc_name,
                            "filing_label": filing_label,
                            "page_num": page_num,
                            "part_index": pi,
                            "header": header,
                            "body": piece,
                            "text": f"{header}\n{piece}",
                            "word_count": len(piece.split()),
                        }
                    )
                    cids.append(cid)
                seen_page_keys[norm_key] = cids

            if ev_snippet:
                snip_words = set(re.findall(r"[a-z0-9]+", ev_snippet.lower()))
                best_cid = None
                best_ov = -1
                chunk_lookup = {r["chunk_id"]: r for r in corpus_rows[-max(len(cids) + 10, 20) :]}
                for cid in cids:
                    row_obj = chunk_lookup.get(cid)
                    if row_obj is None:
                        row_obj = next((r for r in corpus_rows if r["chunk_id"] == cid), None)
                    if row_obj is None:
                        continue
                    cw = set(re.findall(r"[a-z0-9]+", row_obj["body"].lower()))
                    ov = len(snip_words & cw)
                    if ov > best_ov:
                        best_ov = ov
                        best_cid = cid
                if best_cid and best_cid not in gold_chunk_ids:
                    gold_chunk_ids.append(best_cid)
            else:
                for cid in cids:
                    if cid not in gold_chunk_ids:
                        gold_chunk_ids.append(cid)

        year_match = re.findall(r"\b(20\d{2})\b", question + " " + doc_name)
        years = sorted(set(year_match))

        eval_rows.append(
            {
                "query_id": q_id,
                "company": company,
                "doc_name": doc_name,
                "filing_label": filing_label,
                "years": years,
                "question_type": q_type,
                "question": question,
                "gold_answer": answer,
                "gold_chunk_ids": gold_chunk_ids,
                "gold_evidence_snippets": gold_texts,
                "justification": str(rec.get("justification") or "").strip(),
            }
        )

    # Extract 100 clean verbatim 10-K factual anchor sentences across diverse companies.
    rng = random.Random(args.seed)
    candidates_by_company: dict[str, list[dict[str, Any]]] = {}
    seen_sent: set[str] = set()
    for ch in corpus_rows:
        for sent in _extract_clean_prose_sentences(ch["body"]):
            key = sent.lower()
            if key in seen_sent:
                continue
            seen_sent.add(key)
            candidates_by_company.setdefault(ch["company"], []).append(
                {
                    "anchor_id": f"anc_{len(seen_sent):04d}",
                    "company": ch["company"],
                    "doc_name": ch["doc_name"],
                    "filing_label": ch["filing_label"],
                    "chunk_id": ch["chunk_id"],
                    "doc_text": ch["text"],
                    "sentence": sent,
                }
            )

    for comp in candidates_by_company:
        rng.shuffle(candidates_by_company[comp])

    anchors: list[dict[str, Any]] = []
    companies = sorted(candidates_by_company.keys())
    round_idx = 0
    while len(anchors) < args.n_anchors:
        added = False
        for comp in companies:
            pool = candidates_by_company[comp]
            if round_idx < len(pool):
                anchors.append(pool[round_idx])
                added = True
                if len(anchors) >= args.n_anchors:
                    break
        if not added:
            break
        round_idx += 1

    # Save artifacts
    _write_jsonl(out_dir / "corpus_10k.jsonl", corpus_rows)
    _write_jsonl(out_dir / "eval_queries.jsonl", eval_rows)
    _write_jsonl(out_dir / "clean_10k_anchors.jsonl", anchors)
    n_halubench = _export_halubench_finance(out_dir / "halubench_finance.jsonl")

    word_counts = [r["word_count"] for r in corpus_rows]
    summary = {
        "n_eval_queries": len(eval_rows),
        "n_corpus_chunks": len(corpus_rows),
        "n_companies": len({r["company"] for r in corpus_rows}),
        "chunk_words_min": min(word_counts) if word_counts else 0,
        "chunk_words_median": sorted(word_counts)[len(word_counts) // 2] if word_counts else 0,
        "chunk_words_max": max(word_counts) if word_counts else 0,
        "n_clean_anchors": len(anchors),
        "n_anchor_companies": len({a["company"] for a in anchors}),
        "n_halubench_finance": n_halubench,
        "question_types": {},
    }
    for r in eval_rows:
        qt = r["question_type"]
        summary["question_types"][qt] = summary["question_types"].get(qt, 0) + 1

    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
