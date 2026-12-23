#!/usr/bin/env python3
"""GPU benchmark, calibration, zero-shot HaluBench verification, and real trace export for FinGuard.

Phases (run separately or chained so each phase cleanly releases GPU memory):
  --phase calibrate    Verify exact sentence-boundary cache rollback + run two-step label-free calibration
  --phase halubench    Zero-shot AUROC check on PatronusAI/HaluBench FinanceBench subset
  --phase e2e          Paired Baseline RAG vs FinGuard (Rollback + Mitigation) on FinanceBench questions
  --phase judge        Independent Lettuce-Large blind scoring of Baseline vs FinGuard sentences
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PROBETOK_REPO = Path(os.environ.get("PROBETOK_REPO") or (REPO_ROOT.parent / "ProbeTok-ICLR-2027-Code"))
for p in (str(REPO_ROOT), str(PROBETOK_REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)


def _reserve_vram(gb: float) -> None:
    import torch

    if gb > 0 and torch.cuda.is_available():
        buf = torch.empty(int(gb * (1 << 30)), dtype=torch.uint8, device="cuda")
        del buf


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _public_ckpt_path(ckpt_path: Path) -> str:
    try:
        return str(ckpt_path.resolve().relative_to(PROBETOK_REPO.resolve()))
    except ValueError:
        return ckpt_path.name


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _load_model_and_detector(backbone_name: str, ckpt_path: Path, reserve_gb: float, local_files_only: bool):
    from probetok.backbones import get_backbone
    from probetok.detector import load_checkpoint

    bundle = get_backbone(backbone_name).load(device="cuda", local_files_only=local_files_only)
    _reserve_vram(reserve_gb)
    det, meta = load_checkpoint(ckpt_path)
    det = det.to(bundle.device).eval()
    return bundle, det, meta


def _verify_gpu_rollback_equivalence(bundle: Any, det: Any) -> dict[str, Any]:
    import torch
    from probetok.backbones.base import autocast
    from probetok.cache import caches_equal, make_cache
    from probetok.data import render_chat_prompt

    prompt = "Documents:\nData Center revenue rose 217% to $47.5 billion.\n\nQuestion: Summarize Data Center revenue."
    pt = render_chat_prompt(bundle.tokenizer, prompt)
    ids = bundle.tokenizer(pt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(bundle.device)

    cache = make_cache(bundle.backbone.family, bundle.core)
    with torch.no_grad(), autocast(bundle.device):
        bundle.core(**bundle.backbone.core_kwargs(bundle.core, cache, input_ids=ids))
    snap = bundle.backbone.snapshot_cache(cache)

    extra = bundle.tokenizer(" Hyperscale cloud accounted for 68.4%.", add_special_tokens=False, return_tensors="pt")["input_ids"].to(bundle.device)
    with torch.no_grad(), autocast(bundle.device):
        for i in range(extra.size(1)):
            tok = extra[:, i : i + 1]
            bundle.core(**bundle.backbone.core_kwargs(bundle.core, cache, input_ids=tok))

    t0 = time.perf_counter()
    bundle.backbone.restore_cache(cache, snap)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    rb_ms = (time.perf_counter() - t0) * 1000.0

    # Compare against clean fresh prefill of exact prompt
    ref_cache = make_cache(bundle.backbone.family, bundle.core)
    with torch.no_grad(), autocast(bundle.device):
        bundle.core(**bundle.backbone.core_kwargs(bundle.core, ref_cache, input_ids=ids))

    eq = bool(caches_equal(cache, ref_cache, atol=0.0))
    return {"exact_caches_equal": eq, "rollback_ms": round(rb_ms, 3), "prompt_tokens": int(ids.size(1)), "rolled_back_tokens": int(extra.size(1))}


def phase_calibrate(args: argparse.Namespace) -> None:
    from probetok.data import attach_tokens
    from probetok.train import score_dataset

    from finguard.calibration import CalibrationResult, align_with_clean_anchors, compute_source_calibration

    backbone = args.backbone
    ckpt_path = args.checkpoint or (PROBETOK_REPO / "checkpoints/expanded_sel" / f"rt-{backbone}_i101.pt")
    rt_path = PROBETOK_REPO / f"data/base/ragtruth/{backbone}.jsonl"
    anchor_path = REPO_ROOT / "data/clean_10k_anchors.jsonl"

    bundle, det, _ = _load_model_and_detector(backbone, ckpt_path, args.reserve_gb, args.local_files_only)

    # 1. Verify exact GPU KV/GDN cache rollback
    rb_check = _verify_gpu_rollback_equivalence(bundle, det)
    print("GPU Rollback Check:", json.dumps(rb_check), flush=True)
    if not rb_check["exact_caches_equal"]:
        raise RuntimeError(f"GPU rollback equivalence failed: {rb_check}")

    # 2. Step 1: Source-domain RAGTruth train prior shift + QA val split fixed-FPR thresholds
    rt_rows = _load_jsonl(rt_path)
    train_labels = [int(s["y"]) for r in rt_rows if r.get("split") == "train" for s in r.get("sentences", [])]
    val_qa_rows = [r for r in rt_rows if r.get("split") == "val" and str(r.get("task_type") or "").upper() == "QA"]
    print(f"Scoring {len(val_qa_rows)} RAGTruth val QA responses for source thresholds...", flush=True)

    val_samples = []
    for r in val_qa_rows:
        samp = attach_tokens(r, bundle.tokenizer, label_key="y", require_labels=True, strict=False, pin_memory=False)
        if samp is not None:
            val_samples.append(samp)

    val_preds = score_dataset(bundle, det, val_samples, mode="packed", truncate_readout=True)
    val_neg = [float(s["logit"]) for r in val_preds for s in r["sents"] if int(s["y"]) == 0]
    val_pos = [float(s["logit"]) for r in val_preds for s in r["sents"] if int(s["y"]) == 1]
    source_cal = compute_source_calibration(train_labels, val_neg, val_pos)

    # 3. Step 2: Target-domain label-free 10-K anchor sentence alignment
    anchors = _load_jsonl(anchor_path)
    print(f"Scoring {len(anchors)} clean verbatim 10-K anchor sentences...", flush=True)
    anchor_samples = []
    for idx, a in enumerate(anchors):
        prompt = (
            "Answer the question strictly using the provided SEC 10-K filing excerpt.\n\n"
            f"Documents:\nDocument A:\n{a['doc_text']}\n\n"
            f"Question: State a verified fact from this {a['company']} filing excerpt.\n\nAnswer:"
        )
        sent = str(a["sentence"])
        rec = {
            "global_index": idx,
            "split": "test",
            "prompt": prompt,
            "response": sent,
            "sentences": [{"sent_index": 0, "start": 0, "end": len(sent), "text": sent}],
        }
        samp = attach_tokens(rec, bundle.tokenizer, require_labels=False, strict=False, pin_memory=False)
        if samp is not None:
            anchor_samples.append(samp)

    anc_preds = score_dataset(bundle, det, anchor_samples, mode="packed", truncate_readout=True)
    anc_logits = [float(r["sents"][0]["logit"]) for r in anc_preds if r["sents"]]
    anchor_cal = align_with_clean_anchors(source_cal, anc_logits)
    source_cal["rollback_equivalence_check"] = rb_check

    cal_res = CalibrationResult(
        backbone=backbone,
        checkpoint=_public_ckpt_path(ckpt_path),
        prior_shift=float(source_cal["prior_shift"]),
        default_profile="balanced_fpr05",
        thresholds=anchor_cal["aligned_thresholds"],
        source_stats=source_cal,
        anchor_stats=anchor_cal,
    )
    out_path = REPO_ROOT / "data/calibration_report.json"
    cal_res.save(out_path)
    print(json.dumps(cal_res.to_dict(), indent=2), flush=True)


def phase_halubench(args: argparse.Namespace) -> None:
    import math
    from probetok.data import attach_tokens
    from probetok.metrics import roc_auc
    from probetok.train import score_dataset

    from finguard.calibration import CalibrationResult

    backbone = args.backbone
    ckpt_path = args.checkpoint or (PROBETOK_REPO / "checkpoints/expanded_sel" / f"rt-{backbone}_i101.pt")
    hb_path = REPO_ROOT / "data/halubench_finance.jsonl"
    cal_path = REPO_ROOT / "data/calibration_report.json"

    rows = _load_jsonl(hb_path)
    if args.limit > 0:
        rng = random.Random(args.seed)
        pos = [r for r in rows if int(r["label"]) == 1]
        neg = [r for r in rows if int(r["label"]) == 0]
        rng.shuffle(pos)
        rng.shuffle(neg)
        half = args.limit // 2
        rows = pos[:half] + neg[: args.limit - half]
        rng.shuffle(rows)

    bundle, det, _ = _load_model_and_detector(backbone, ckpt_path, args.reserve_gb, args.local_files_only)
    cal = CalibrationResult.load(cal_path) if cal_path.is_file() else None

    samples = []
    skipped = 0
    for idx, r in enumerate(rows):
        ans = str(r["answer"]).strip()
        passage = str(r["passage"]).strip()
        if not ans or not passage:
            skipped += 1
            continue
        # Cap ultra-long passages cleanly so single-GPU 24 GB VRAM remains safe
        if len(passage.split()) > 1100:
            passage = " ".join(passage.split()[:1100])
        prompt = (
            "Answer the question using only facts in the provided financial document.\n\n"
            f"Documents:\nDocument A:\n{passage}\n\n"
            f"Question: {str(r['question']).strip()}\n\nAnswer:"
        )
        rec = {
            "global_index": idx,
            "split": "test",
            "prompt": prompt,
            "response": ans,
            "sentences": [{"sent_index": 0, "start": 0, "end": len(ans), "text": ans}],
        }
        samp = attach_tokens(rec, bundle.tokenizer, require_labels=False, strict=False, pin_memory=False)
        if samp is None:
            skipped += 1
            continue
        samp.sentences[0].label = int(r["label"])
        samples.append(samp)

    t0 = time.perf_counter()
    preds = score_dataset(bundle, det, samples, mode="packed", truncate_readout=True)
    dt = time.perf_counter() - t0
    ys = [int(s["y"]) for r in preds for s in r["sents"]]
    sc = [float(s["logit"]) for r in preds for s in r["sents"]]
    auroc = roc_auc(ys, sc)

    report: dict[str, Any] = {
        "benchmark": "PatronusAI/HaluBench (FinanceBench subset, zero-shot)",
        "backbone": backbone,
        "checkpoint": _public_ckpt_path(ckpt_path),
        "n_scored": len(ys),
        "n_skipped": skipped,
        "n_pos_hallucinated": sum(ys),
        "n_neg_supported": len(ys) - sum(ys),
        "auroc": round(auroc, 4),
        "wall_seconds": round(dt, 2),
        "ms_per_item": round(1000.0 * dt / max(len(ys), 1), 2),
    }
    if cal is not None:
        thr = cal.default_threshold
        tp = sum(1 for y, s in zip(ys, sc) if y == 1 and s >= thr)
        fp = sum(1 for y, s in zip(ys, sc) if y == 0 and s >= thr)
        fn = sum(1 for y, s in zip(ys, sc) if y == 1 and s < thr)
        tn = sum(1 for y, s in zip(ys, sc) if y == 0 and s < thr)
        report["at_frozen_threshold"] = {
            "profile": cal.default_profile,
            "threshold": round(thr, 4),
            "recall_tpr": round(tp / max(tp + fn, 1), 4),
            "fpr": round(fp / max(fp + tn, 1), 4),
            "precision": round(tp / max(tp + fp, 1), 4),
            "f1": round(2 * tp / max(2 * tp + fp + fn, 1), 4),
        }

    _write_json(REPO_ROOT / "artifacts/halubench_finance_eval.json", report)
    print(json.dumps(report, indent=2), flush=True)


def phase_e2e(args: argparse.Namespace) -> None:
    import torch

    from finguard.calibration import CalibrationResult, ThresholdCalibrator
    from finguard.engine import FinGuardEngine
    from finguard.retriever import FinancialHybridRetriever, format_rag_prompt

    backbone = args.backbone
    ckpt_path = args.checkpoint or (PROBETOK_REPO / "checkpoints/expanded_sel" / f"rt-{backbone}_i101.pt")
    cal = CalibrationResult.load(REPO_ROOT / "data/calibration_report.json")
    retriever = FinancialHybridRetriever.from_jsonl(REPO_ROOT / "data/corpus_10k.jsonl", enable_neural=True)
    queries = _load_jsonl(REPO_ROOT / "data/eval_queries.jsonl")

    # Deterministic stratified selection across the 3 FinanceBench question types
    rng = random.Random(args.seed)
    by_type: dict[str, list[dict[str, Any]]] = {}
    for q in queries:
        by_type.setdefault(str(q.get("question_type") or "general"), []).append(q)
    for k in by_type:
        rng.shuffle(by_type[k])

    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < args.n_queries:
        added = False
        for k in sorted(by_type):
            if idx < len(by_type[k]):
                selected.append(by_type[k][idx])
                added = True
                if len(selected) >= args.n_queries:
                    break
        if not added:
            break
        idx += 1

    bundle, det, _ = _load_model_and_detector(backbone, ckpt_path, args.reserve_gb, args.local_files_only)
    if args.threshold_override is not None:
        cal.thresholds[args.profile] = float(args.threshold_override)
    engine = FinGuardEngine(bundle, det, ThresholdCalibrator(cal, profile=args.profile))

    rows_out: list[dict[str, Any]] = []
    base_flagged = 0
    fg_flagged = 0
    total_base_sents = 0
    total_fg_sents = 0
    total_rollbacks = 0
    total_regen = 0
    total_dropped = 0
    probe_ms_all: list[float] = []
    rb_ms_all: list[float] = []
    base_ms_all: list[float] = []
    fg_ms_all: list[float] = []
    n_docs_all: list[int] = []
    any_gold_hits = 0
    all_gold_hits = 0

    peak_vram_gb = 0.0
    for qi, q in enumerate(selected, start=1):
        question = str(q["question"])
        docs = retriever.retrieve(question, top_k=None, min_k=3, max_k=6, mode="hybrid")
        n_docs_all.append(len(docs))
        gold_ids = set(q.get("gold_chunk_ids") or [])
        got_ids = {d.chunk_id for d in docs}
        if gold_ids & got_ids:
            any_gold_hits += 1
        if gold_ids and gold_ids <= got_ids:
            all_gold_hits += 1
        prompt = format_rag_prompt(question, docs, style="analyst_brief")

        res_det = engine.generate(prompt, mode="detect_only", max_new_tokens=args.max_new_tokens, seed=args.seed + qi)
        res_mit = engine.generate(prompt, mode="mitigate", max_new_tokens=args.max_new_tokens, seed=args.seed + qi)

        if torch.cuda.is_available():
            peak_vram_gb = max(peak_vram_gb, torch.cuda.max_memory_allocated() / (1 << 30))

        b_sents = res_det["sentences"]
        m_sents = res_mit["sentences"]
        b_bad = sum(1 for s in b_sents if s.get("flagged"))
        m_bad = sum(1 for s in m_sents if s.get("flagged"))
        base_flagged += b_bad
        fg_flagged += m_bad
        total_base_sents += len(b_sents)
        total_fg_sents += len(m_sents)
        total_rollbacks += int(res_mit["stats"]["n_rollbacks"])
        total_regen += int(res_mit["stats"]["n_regenerated"])
        total_dropped += int(res_mit["stats"]["n_dropped"])

        for s in b_sents:
            if s.get("probe_ms"):
                probe_ms_all.append(float(s["probe_ms"]))
        if res_mit["stats"]["total_rollback_ms"] > 0:
            rb_ms_all.append(float(res_mit["stats"]["total_rollback_ms"]))
        base_ms_all.append(float(res_det["stats"]["total_ms"]))
        fg_ms_all.append(float(res_mit["stats"]["total_ms"]))

        rec = {
            "query_id": q["query_id"],
            "company": q["company"],
            "filing_label": q["filing_label"],
            "question_type": q["question_type"],
            "question": question,
            "gold_answer": q["gold_answer"],
            "documents": [d.to_dict() for d in docs],
            "baseline_detect_only": {
                "response_text": res_det["response_text"],
                "sentences": b_sents,
                "stats": res_det["stats"],
            },
            "finguard_mitigate": {
                "response_text": res_mit["response_text"],
                "sentences": m_sents,
                "stats": res_mit["stats"],
            },
        }
        rows_out.append(rec)
        print(
            f"[{qi:02d}/{len(selected)}] {q['company']:<18} base_sents={len(b_sents)} flagged={b_bad} "
            f"-> fg_sents={len(m_sents)} regen={res_mit['stats']['n_regenerated']} drop={res_mit['stats']['n_dropped']} "
            f"probe={res_det['stats']['mean_probe_ms']:.1f}ms",
            flush=True,
        )

    _write_jsonl(REPO_ROOT / "artifacts/e2e_financebench_results.jsonl", rows_out)

    # Also build rich demo traces for docs/index.html prioritizing real examples where ProbeTok flagged >=1 sentence
    def _case_rank(r: dict[str, Any]) -> tuple[int, int, int, int]:
        n_reg = int(r["finguard_mitigate"]["stats"]["n_regenerated"])
        n_rb = int(r["finguard_mitigate"]["stats"]["n_rollbacks"])
        n_s = len(r["baseline_detect_only"]["sentences"])
        has_mix = 1 if (0 < sum(1 for s in r["baseline_detect_only"]["sentences"] if s.get("flagged")) < n_s) else 0
        return (n_reg, has_mix, n_rb, 1 if 3 <= n_s <= 7 else 0)

    ranked = sorted(rows_out, key=_case_rank, reverse=True)
    # Pick up to 4 diverse companies
    picked_traces: list[dict[str, Any]] = []
    seen_comp: set[str] = set()
    for r in ranked:
        if r["company"] in seen_comp and len(ranked) > 4:
            continue
        seen_comp.add(r["company"])
        picked_traces.append(r)
        if len(picked_traces) >= 4:
            break

    _write_json(REPO_ROOT / "artifacts/demo_traces.json", {"backbone": backbone, "threshold": cal.default_threshold, "profile": cal.default_profile, "cases": picked_traces})

    summary = {
        "backbone": backbone,
        "checkpoint": _public_ckpt_path(ckpt_path),
        "n_queries": len(rows_out),
        "retrieval_mode": "neural_hybrid_rerank_adaptive" if retriever.neural_enabled else "lexical_hybrid_adaptive",
        "mean_retrieved_chunks": round(sum(n_docs_all) / max(len(n_docs_all), 1), 2),
        "retrieval_any_gold_hit_rate": round(any_gold_hits / max(len(rows_out), 1), 4),
        "retrieval_all_gold_hit_rate": round(all_gold_hits / max(len(rows_out), 1), 4),
        "threshold": round(cal.default_threshold, 6),
        "profile": cal.default_profile,
        "baseline_sentences": total_base_sents,
        "baseline_probetok_flagged_sents": base_flagged,
        "baseline_probetok_flagged_rate": round(base_flagged / max(total_base_sents, 1), 4),
        "finguard_sentences": total_fg_sents,
        "finguard_probetok_flagged_sents": fg_flagged,
        "finguard_rollbacks": total_rollbacks,
        "finguard_regenerated_accepted": total_regen,
        "finguard_dropped_unsupported": total_dropped,
        "mean_probe_ms_per_sent": round(sum(probe_ms_all) / max(len(probe_ms_all), 1), 2),
        "mean_rollback_ms_per_triggered_query": round(sum(rb_ms_all) / max(len(rb_ms_all), 1), 2) if rb_ms_all else 0.0,
        "mean_baseline_total_ms": round(sum(base_ms_all) / max(len(base_ms_all), 1), 2),
        "mean_finguard_total_ms": round(sum(fg_ms_all) / max(len(fg_ms_all), 1), 2),
        "extra_detector_model_vram_mb": 0,
        "peak_allocated_vram_gb": round(peak_vram_gb, 2),
    }
    _write_json(REPO_ROOT / "artifacts/e2e_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def phase_judge(args: argparse.Namespace) -> None:
    """Independent blind evaluation using locally cached Lettuce-Large ModernBERT detector."""
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    rows = _load_jsonl(REPO_ROOT / "artifacts/e2e_financebench_results.jsonl")
    model_id = "KRLabsOrg/lettucedect-large-modernbert-en-v1"
    from probetok.backbones.base import resolve_local_snapshot

    src = resolve_local_snapshot(model_id)
    tok = AutoTokenizer.from_pretrained(src, local_files_only=True)
    model = AutoModelForTokenClassification.from_pretrained(src, local_files_only=True).to("cuda").eval()
    _reserve_vram(1.0)

    def _score_sentence(context_text: str, answer_prefix_plus_sent: str, sent_text: str) -> float:
        text_a = context_text
        enc = tok(
            text_a,
            answer_prefix_plus_sent,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
            return_offsets_mapping=True,
        )
        offsets = enc.pop("offset_mapping")[0].tolist()
        seq_ids = enc.sequence_ids(0)
        enc = {k: v.to("cuda") for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits[0]
            probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()
        sent_start = max(0, answer_prefix_plus_sent.rfind(sent_text))
        sent_end = sent_start + len(sent_text)
        vals = [
            probs[i]
            for i, (sid, (cs, ce)) in enumerate(zip(seq_ids, offsets))
            if sid == 1 and ce > sent_start and cs < sent_end
        ]
        if not vals:
            ans_vals = [probs[i] for i, sid in enumerate(seq_ids) if sid == 1]
            vals = ans_vals if ans_vals else [0.0]
        return float(max(vals))

    base_scores: list[float] = []
    fg_scores: list[float] = []
    base_resp_bad = 0
    fg_resp_bad = 0
    regen_improved = 0
    regen_total = 0

    per_query = []
    for r in rows:
        ctx = "\n\n".join(d["text"] for d in r["documents"])
        b_sents = r["baseline_detect_only"]["sentences"]
        m_sents = r["finguard_mitigate"]["sentences"]

        b_sc = []
        prefix = ""
        for s in b_sents:
            prefix = (prefix + " " + s["text"]).strip()
            p = _score_sentence(ctx, prefix, s["text"])
            b_sc.append(p)
            base_scores.append(p)
        if b_sc and max(b_sc) >= 0.5:
            base_resp_bad += 1

        m_sc = []
        prefix = ""
        for s in m_sents:
            prefix = (prefix + " " + s["text"]).strip()
            p = _score_sentence(ctx, prefix, s["text"])
            m_sc.append(p)
            fg_scores.append(p)
            if s.get("regenerated") and s.get("bad_text"):
                old_prefix = (prefix[: max(0, prefix.rfind(s["text"]))] + s["bad_text"]).strip()
                p_bad = _score_sentence(ctx, old_prefix, s["bad_text"])
                regen_total += 1
                if p < p_bad:
                    regen_improved += 1
        if m_sc and max(m_sc) >= 0.5:
            fg_resp_bad += 1

        per_query.append(
            {
                "query_id": r["query_id"],
                "company": r["company"],
                "baseline_lettuce_sent_scores": [round(x, 4) for x in b_sc],
                "finguard_lettuce_sent_scores": [round(x, 4) for x in m_sc],
            }
        )

    b_rate = sum(1 for x in base_scores if x >= 0.5) / max(len(base_scores), 1)
    m_rate = sum(1 for x in fg_scores if x >= 0.5) / max(len(fg_scores), 1)
    b_resp_rate = base_resp_bad / max(len(rows), 1)
    m_resp_rate = fg_resp_bad / max(len(rows), 1)

    report = {
        "independent_judge": model_id,
        "judge_threshold": 0.5,
        "n_queries": len(rows),
        "baseline_sentences": len(base_scores),
        "finguard_sentences": len(fg_scores),
        "baseline_unsupported_sent_rate": round(b_rate, 4),
        "finguard_unsupported_sent_rate": round(m_rate, 4),
        "sent_rate_abs_change": round(m_rate - b_rate, 4),
        "sent_rate_rel_reduction_pct": round(100.0 * (b_rate - m_rate) / max(b_rate, 1e-6), 1) if b_rate > 0 else 0.0,
        "baseline_mean_risk_prob": round(sum(base_scores) / max(len(base_scores), 1), 4),
        "finguard_mean_risk_prob": round(sum(fg_scores) / max(len(fg_scores), 1), 4),
        "baseline_response_hallucination_rate": round(b_resp_rate, 4),
        "finguard_response_hallucination_rate": round(m_resp_rate, 4),
        "regenerated_sentences_scored": regen_total,
        "regenerated_sentences_lower_risk": regen_improved,
        "per_query": per_query,
    }
    _write_json(REPO_ROOT / "artifacts/independent_judge_eval.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "per_query"}, indent=2), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("calibrate", "halubench", "e2e", "judge"), required=True)
    ap.add_argument("--backbone", default="qwen35")
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--profile", default="balanced_fpr05")
    ap.add_argument("--reserve-gb", type=float, default=1.5)
    ap.add_argument("--n-queries", type=int, default=45)
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--max-new-tokens", type=int, default=220)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threshold-override", type=float, default=None)
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()

    if args.phase == "calibrate":
        phase_calibrate(args)
    elif args.phase == "halubench":
        phase_halubench(args)
    elif args.phase == "e2e":
        phase_e2e(args)
    elif args.phase == "judge":
        phase_judge(args)
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
