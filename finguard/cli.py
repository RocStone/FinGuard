"""Command-line entry point for FinGuard."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from .calibration import CalibrationResult, ThresholdCalibrator, calibrate_corpus_method_a
from .retriever import FinancialHybridRetriever, format_rag_prompt
from .server import FinGuardService, create_server

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROBETOK_REPO = Path(os.environ.get("PROBETOK_REPO") or (REPO_ROOT.parent / "ProbeTok-ICLR-2027-Code"))


def _ensure_probetok_importable(probetok_repo: Path) -> None:
    if str(probetok_repo) not in sys.path and probetok_repo.is_dir():
        sys.path.insert(0, str(probetok_repo))


def _load_calibration(args: argparse.Namespace) -> CalibrationResult:
    cal_path = getattr(args, "calibration", None)
    if cal_path is not None and Path(cal_path).is_file():
        return CalibrationResult.load(cal_path)
    return CalibrationResult.builtin(args.backbone)


def _load_gpu_engine(args: argparse.Namespace):
    _ensure_probetok_importable(args.probetok_repo)
    import torch
    from probetok.backbones import get_backbone
    from probetok.detector import load_checkpoint

    from .engine import FinGuardEngine

    ckpt_path = args.checkpoint or (args.probetok_repo / "checkpoints/expanded_sel" / f"rt-{args.backbone}_i101.pt")
    cal = _load_calibration(args)
    bundle = get_backbone(args.backbone).load(device=args.device, local_files_only=args.local_files_only)
    if args.reserve_gb > 0 and torch.cuda.is_available():
        buf = torch.empty(int(args.reserve_gb * (1 << 30)), dtype=torch.uint8, device="cuda")
        del buf
    det, _ = load_checkpoint(ckpt_path)
    engine = FinGuardEngine(bundle, det, ThresholdCalibrator(cal, profile=getattr(args, "profile", None)))
    return engine, cal


def _parse_top_k(raw: Any) -> int | None:
    if raw is None or str(raw).strip().lower() in ("", "none", "adaptive", "auto"):
        return None
    val = int(raw)
    return None if val <= 0 else val


def _load_input_rows(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON array or JSONL file at {path}")
    return data


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--corpus", type=Path, default=REPO_ROOT / "data/corpus_10k.jsonl")
    p.add_argument("--calibration", type=Path, default=REPO_ROOT / "data/calibration_report.json")
    p.add_argument("--profile", default=None, help="Threshold preset: strict_fpr10, balanced_fpr05, or conservative_fpr02.")
    p.add_argument("--threshold", type=float, default=None, help="Explicit numeric logit threshold override.")
    p.add_argument("--backbone", default="qwen35")
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--probetok-repo", type=Path, default=DEFAULT_PROBETOK_REPO)
    p.add_argument("--device", default="cuda")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--reserve-gb", type=float, default=1.5)
    p.add_argument("--no-neural-retrieval", action="store_true", help="Disable BGE bi-encoder and reranker (lexical hybrid only).")
    p.add_argument("--top-k", default="adaptive", help="Integer K or 'adaptive' for dynamic 3 to 10 chunks.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="finguard", description="FinGuard: Real-Time Hallucination Guardrail for Financial RAG.")
    sub = ap.add_subparsers(dest="command", required=True)

    p_ret = sub.add_parser("retrieve", help="Test hybrid + neural reranker retrieval on a financial question.")
    p_ret.add_argument("--corpus", type=Path, default=REPO_ROOT / "data/corpus_10k.jsonl")
    p_ret.add_argument("--question", required=True)
    p_ret.add_argument("--top-k", default="adaptive", help="Integer K or 'adaptive' (3 to 10 chunks).")
    p_ret.add_argument("--mode", choices=("hybrid", "lexical_hybrid", "bm25", "tfidf"), default="hybrid")
    p_ret.add_argument("--no-neural-retrieval", action="store_true")

    p_eval_ret = sub.add_parser("eval-retriever", help="Measure BM25 vs TF-IDF vs Hybrid vs Reranked Adaptive Recall@K.")
    p_eval_ret.add_argument("--corpus", type=Path, default=REPO_ROOT / "data/corpus_10k.jsonl")
    p_eval_ret.add_argument("--queries", type=Path, default=REPO_ROOT / "data/eval_queries.jsonl")
    p_eval_ret.add_argument("--no-neural-retrieval", action="store_true")
    p_eval_ret.add_argument("--retriever-device", default="cpu")
    p_eval_ret.add_argument("--out", type=Path, default=None)

    p_cal = sub.add_parser("calibrate", help="Run Method A threshold verification on a custom document corpus.")
    p_cal.add_argument("--corpus", type=Path, required=True)
    p_cal.add_argument("--out", type=Path, required=True)
    p_cal.add_argument("--n-anchors", type=int, default=100)
    p_cal.add_argument("--seed", type=int, default=42)
    p_cal.add_argument("--backbone", default="qwen35")
    p_cal.add_argument("--checkpoint", type=Path, default=None)
    p_cal.add_argument("--probetok-repo", type=Path, default=DEFAULT_PROBETOK_REPO)
    p_cal.add_argument("--device", default="cuda")
    p_cal.add_argument("--local-files-only", action="store_true")
    p_cal.add_argument("--reserve-gb", type=float, default=1.5)

    p_ask = sub.add_parser("ask", help="Retrieve filing excerpts and stream an answer with real-time ProbeTok guardrail.")
    p_ask.add_argument("--question", required=True)
    p_ask.add_argument("--mode", choices=("mitigate", "detect_only", "plain"), default="mitigate")
    p_ask.add_argument("--max-new-tokens", type=int, default=240)
    _add_model_args(p_ask)

    p_batch_ask = sub.add_parser("batch-ask", help="Run guarded RAG generation over a JSONL/JSON batch of questions.")
    p_batch_ask.add_argument("--input", type=Path, required=True)
    p_batch_ask.add_argument("--output", type=Path, required=True)
    p_batch_ask.add_argument("--mode", choices=("mitigate", "detect_only", "plain"), default="mitigate")
    p_batch_ask.add_argument("--max-new-tokens", type=int, default=240)
    p_batch_ask.add_argument("--seed", type=int, default=42)
    _add_model_args(p_batch_ask)

    p_ver = sub.add_parser("verify", help="Verify an external or closed-source model response against retrieved excerpts.")
    p_ver.add_argument("--question", required=True)
    p_ver.add_argument("--response", required=True)
    _add_model_args(p_ver)

    p_batch_ver = sub.add_parser("batch-verify", help="Score a JSONL/JSON batch of external model responses.")
    p_batch_ver.add_argument("--input", type=Path, required=True)
    p_batch_ver.add_argument("--output", type=Path, required=True)
    _add_model_args(p_batch_ver)

    p_srv = sub.add_parser("serve", help="Serve the local live playground, guided demo, and thread-safe SSE API.")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.add_argument("--static-dir", type=Path, default=REPO_ROOT / "docs")
    p_srv.add_argument("--playground", type=Path, default=REPO_ROOT / "finguard/static/playground.html")
    p_srv.add_argument("--no-gpu", action="store_true", help="Serve web UI and retrieval API without loading a GPU model.")
    _add_model_args(p_srv)

    args = ap.parse_args(argv)

    if args.command == "retrieve":
        enable_neural = False if args.no_neural_retrieval else None
        ret = FinancialHybridRetriever.from_jsonl(args.corpus, enable_neural=enable_neural)
        docs = ret.retrieve(args.question, top_k=_parse_top_k(args.top_k), mode=args.mode)
        print(json.dumps([d.to_dict() for d in docs], indent=2, ensure_ascii=False))
        return 0

    if args.command == "eval-retriever":
        enable_neural = False if args.no_neural_retrieval else None
        ret = FinancialHybridRetriever.from_jsonl(
            args.corpus,
            enable_neural=enable_neural,
            retriever_device=args.retriever_device,
        )
        queries = [json.loads(line) for line in args.queries.read_text(encoding="utf-8").splitlines() if line.strip()]
        report = ret.evaluate_recall(queries)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "calibrate":
        _ensure_probetok_importable(args.probetok_repo)
        import torch
        from probetok.backbones import get_backbone
        from probetok.detector import load_checkpoint

        chunks = _load_input_rows(args.corpus)
        ckpt_path = args.checkpoint or (args.probetok_repo / "checkpoints/expanded_sel" / f"rt-{args.backbone}_i101.pt")
        bundle = get_backbone(args.backbone).load(device=args.device, local_files_only=args.local_files_only)
        if args.reserve_gb > 0 and torch.cuda.is_available():
            buf = torch.empty(int(args.reserve_gb * (1 << 30)), dtype=torch.uint8, device="cuda")
            del buf
        det, _ = load_checkpoint(ckpt_path)
        res = calibrate_corpus_method_a(
            bundle,
            det,
            chunks,
            backbone=args.backbone,
            n_anchors=args.n_anchors,
            seed=args.seed,
        )
        res.save(args.out)
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    if args.command == "ask":
        enable_neural = False if args.no_neural_retrieval else None
        ret = FinancialHybridRetriever.from_jsonl(args.corpus, enable_neural=enable_neural)
        docs = ret.retrieve(args.question, top_k=_parse_top_k(args.top_k), mode="hybrid")
        prompt = format_rag_prompt(args.question, docs)
        engine, _ = _load_gpu_engine(args)
        for ev in engine.stream_answer(
            prompt,
            mode=args.mode,
            max_new_tokens=args.max_new_tokens,
            threshold=args.threshold,
            emit_tokens=False,
        ):
            print(json.dumps(ev, ensure_ascii=False))
        return 0

    if args.command == "batch-ask":
        enable_neural = False if args.no_neural_retrieval else None
        ret = FinancialHybridRetriever.from_jsonl(args.corpus, enable_neural=enable_neural)
        rows = _load_input_rows(args.input)
        engine, _ = _load_gpu_engine(args)
        top_k = _parse_top_k(args.top_k)
        out_rows: list[dict[str, Any]] = []
        for idx, r in enumerate(rows):
            q = str(r["question"]).strip()
            docs = ret.retrieve(q, top_k=top_k, mode="hybrid")
            prompt = format_rag_prompt(q, docs)
            res = engine.generate(
                prompt,
                mode=args.mode,
                max_new_tokens=args.max_new_tokens,
                threshold=args.threshold,
                seed=args.seed + idx,
            )
            out_rows.append({"id": r.get("id", idx), "question": q, "documents": [d.to_dict() for d in docs], **res})
        _write_jsonl(args.output, out_rows)
        print(json.dumps({"n_processed": len(out_rows), "output": str(args.output)}))
        return 0

    if args.command == "verify":
        enable_neural = False if args.no_neural_retrieval else None
        ret = FinancialHybridRetriever.from_jsonl(args.corpus, enable_neural=enable_neural)
        docs = ret.retrieve(args.question, top_k=_parse_top_k(args.top_k), mode="hybrid")
        prompt = format_rag_prompt(args.question, docs)
        engine, _ = _load_gpu_engine(args)
        res = engine.verify_external_response(prompt, args.response, threshold=args.threshold)
        print(json.dumps({"question": args.question, "documents": [d.to_dict() for d in docs], **res}, indent=2, ensure_ascii=False))
        return 0

    if args.command == "batch-verify":
        enable_neural = False if args.no_neural_retrieval else None
        ret = FinancialHybridRetriever.from_jsonl(args.corpus, enable_neural=enable_neural)
        rows = _load_input_rows(args.input)
        engine, _ = _load_gpu_engine(args)
        top_k = _parse_top_k(args.top_k)
        out_rows = []
        for idx, r in enumerate(rows):
            q = str(r["question"]).strip()
            resp = str(r["response"]).strip()
            docs = ret.retrieve(q, top_k=top_k, mode="hybrid")
            prompt = format_rag_prompt(q, docs)
            res = engine.verify_external_response(prompt, resp, threshold=args.threshold)
            out_rows.append({"id": r.get("id", idx), "question": q, "documents": [d.to_dict() for d in docs], **res})
        _write_jsonl(args.output, out_rows)
        print(json.dumps({"n_processed": len(out_rows), "output": str(args.output)}))
        return 0

    if args.command == "serve":
        enable_neural = False if args.no_neural_retrieval else None
        ret = FinancialHybridRetriever.from_jsonl(args.corpus, enable_neural=enable_neural)
        cal = _load_calibration(args)
        engine = None
        model_name = "retrieval-only"
        cal_info = {
            "profile": args.profile or cal.default_profile,
            "threshold": round(float(args.threshold if args.threshold is not None else cal.thresholds.get(args.profile or cal.default_profile, cal.default_threshold)), 4),
            "prior_shift": round(cal.prior_shift, 4),
            "thresholds": {k: round(float(v), 4) for k, v in cal.thresholds.items()},
        }
        if not args.no_gpu:
            engine, cal = _load_gpu_engine(args)
            model_name = f"{args.backbone} + ProbeTok-sel"
        playground_path = args.playground if args.playground is not None and args.playground.is_file() else None
        svc = FinGuardService(
            ret,
            engine=engine,
            static_dir=args.static_dir,
            playground_path=playground_path,
            model_name=model_name,
            calibration_info=cal_info,
        )
        server = create_server(svc, host=args.host, port=args.port)
        print(
            f"FinGuard serving on http://{args.host}:{args.port} "
            f"(gpu={'on' if engine else 'off'}, neural_rag={'on' if ret.neural_enabled else 'off'})",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
