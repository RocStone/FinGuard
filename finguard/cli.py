"""Command-line entry point for FinGuard."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .calibration import CalibrationResult, ThresholdCalibrator
from .retriever import FinancialHybridRetriever, format_rag_prompt
from .server import FinGuardService, create_server

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROBETOK_REPO = Path(os.environ.get("PROBETOK_REPO") or (REPO_ROOT.parent / "ProbeTok-ICLR-2027-Code"))


def _ensure_probetok_importable(probetok_repo: Path) -> None:
    if str(probetok_repo) not in sys.path and probetok_repo.is_dir():
        sys.path.insert(0, str(probetok_repo))


def _load_gpu_engine(args: argparse.Namespace):
    _ensure_probetok_importable(args.probetok_repo)
    import torch
    from probetok.backbones import get_backbone
    from probetok.detector import load_checkpoint

    from .engine import FinGuardEngine

    ckpt_path = args.checkpoint or (args.probetok_repo / "checkpoints/expanded_sel" / f"rt-{args.backbone}_i101.pt")
    cal_path = args.calibration
    if not cal_path.is_file():
        raise SystemExit(f"Calibration file not found: {cal_path}")
    cal = CalibrationResult.load(cal_path)
    bundle = get_backbone(args.backbone).load(device=args.device, local_files_only=args.local_files_only)
    if args.reserve_gb > 0 and torch.cuda.is_available():
        buf = torch.empty(int(args.reserve_gb * (1 << 30)), dtype=torch.uint8, device="cuda")
        del buf
    det, _ = load_checkpoint(ckpt_path)
    engine = FinGuardEngine(bundle, det, ThresholdCalibrator(cal, profile=args.profile))
    return engine, cal


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="finguard", description="FinGuard: Real-Time Hallucination Guardrail for Financial RAG.")
    sub = ap.add_subparsers(dest="command", required=True)

    p_ret = sub.add_parser("retrieve", help="Test hybrid retrieval on a financial question.")
    p_ret.add_argument("--corpus", type=Path, default=REPO_ROOT / "data/corpus_10k.jsonl")
    p_ret.add_argument("--question", required=True)
    p_ret.add_argument("--top-k", type=int, default=3)

    p_eval_ret = sub.add_parser("eval-retriever", help="Measure BM25 vs TF-IDF vs Hybrid Recall@K on FinanceBench.")
    p_eval_ret.add_argument("--corpus", type=Path, default=REPO_ROOT / "data/corpus_10k.jsonl")
    p_eval_ret.add_argument("--queries", type=Path, default=REPO_ROOT / "data/eval_queries.jsonl")

    p_ask = sub.add_parser("ask", help="Retrieve 10-K excerpts and stream an answer with real-time ProbeTok guardrail.")
    p_ask.add_argument("--question", required=True)
    p_ask.add_argument("--mode", choices=("mitigate", "detect_only", "plain"), default="mitigate")
    p_ask.add_argument("--corpus", type=Path, default=REPO_ROOT / "data/corpus_10k.jsonl")
    p_ask.add_argument("--calibration", type=Path, default=REPO_ROOT / "data/calibration_report.json")
    p_ask.add_argument("--profile", default=None)
    p_ask.add_argument("--backbone", default="qwen35")
    p_ask.add_argument("--checkpoint", type=Path, default=None)
    p_ask.add_argument("--probetok-repo", type=Path, default=DEFAULT_PROBETOK_REPO)
    p_ask.add_argument("--device", default="cuda")
    p_ask.add_argument("--local-files-only", action="store_true")
    p_ask.add_argument("--reserve-gb", type=float, default=1.5)
    p_ask.add_argument("--max-new-tokens", type=int, default=240)

    p_ver = sub.add_parser("verify", help="Verify an external or closed-source model response against retrieved 10-K excerpts.")
    p_ver.add_argument("--question", required=True)
    p_ver.add_argument("--response", required=True)
    p_ver.add_argument("--top-k", type=int, default=3)
    p_ver.add_argument("--corpus", type=Path, default=REPO_ROOT / "data/corpus_10k.jsonl")
    p_ver.add_argument("--calibration", type=Path, default=REPO_ROOT / "data/calibration_report.json")
    p_ver.add_argument("--profile", default=None)
    p_ver.add_argument("--backbone", default="qwen35")
    p_ver.add_argument("--checkpoint", type=Path, default=None)
    p_ver.add_argument("--probetok-repo", type=Path, default=DEFAULT_PROBETOK_REPO)
    p_ver.add_argument("--device", default="cuda")
    p_ver.add_argument("--local-files-only", action="store_true")
    p_ver.add_argument("--reserve-gb", type=float, default=1.5)

    p_srv = sub.add_parser("serve", help="Serve the interactive UI and thread-safe SSE streaming API.")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.add_argument("--corpus", type=Path, default=REPO_ROOT / "data/corpus_10k.jsonl")
    p_srv.add_argument("--static-dir", type=Path, default=REPO_ROOT / "docs")
    p_srv.add_argument("--calibration", type=Path, default=REPO_ROOT / "data/calibration_report.json")
    p_srv.add_argument("--profile", default=None)
    p_srv.add_argument("--backbone", default="qwen35")
    p_srv.add_argument("--checkpoint", type=Path, default=None)
    p_srv.add_argument("--probetok-repo", type=Path, default=DEFAULT_PROBETOK_REPO)
    p_srv.add_argument("--device", default="cuda")
    p_srv.add_argument("--local-files-only", action="store_true")
    p_srv.add_argument("--reserve-gb", type=float, default=1.5)
    p_srv.add_argument("--no-gpu", action="store_true", help="Serve static demo and retrieval API without loading a GPU model.")

    args = ap.parse_args(argv)

    if args.command == "retrieve":
        ret = FinancialHybridRetriever.from_jsonl(args.corpus)
        docs = ret.retrieve(args.question, top_k=args.top_k, mode="hybrid")
        print(json.dumps([d.to_dict() for d in docs], indent=2, ensure_ascii=False))
        return 0

    if args.command == "eval-retriever":
        ret = FinancialHybridRetriever.from_jsonl(args.corpus)
        queries = [json.loads(line) for line in args.queries.read_text(encoding="utf-8").splitlines() if line.strip()]
        print(json.dumps(ret.evaluate_recall(queries), indent=2))
        return 0

    if args.command == "ask":
        ret = FinancialHybridRetriever.from_jsonl(args.corpus)
        docs = ret.retrieve(args.question, top_k=3, mode="hybrid")
        prompt = format_rag_prompt(args.question, docs)
        engine, _ = _load_gpu_engine(args)
        for ev in engine.stream_answer(prompt, mode=args.mode, max_new_tokens=args.max_new_tokens, emit_tokens=False):
            print(json.dumps(ev, ensure_ascii=False))
        return 0

    if args.command == "verify":
        ret = FinancialHybridRetriever.from_jsonl(args.corpus)
        docs = ret.retrieve(args.question, top_k=args.top_k, mode="hybrid")
        prompt = format_rag_prompt(args.question, docs)
        engine, _ = _load_gpu_engine(args)
        res = engine.verify_external_response(prompt, args.response)
        print(json.dumps({"question": args.question, "documents": [d.to_dict() for d in docs], **res}, indent=2, ensure_ascii=False))
        return 0

    if args.command == "serve":
        ret = FinancialHybridRetriever.from_jsonl(args.corpus)
        engine = None
        cal_info = {}
        model_name = "offline-replay-only"
        if not args.no_gpu:
            engine, cal = _load_gpu_engine(args)
            cal_info = {
                "profile": engine.calibrator.profile,
                "threshold": round(engine.calibrator.threshold, 4),
                "prior_shift": round(cal.prior_shift, 4),
            }
            model_name = f"{args.backbone} + ProbeTok-sel"
        svc = FinGuardService(
            ret,
            engine=engine,
            static_dir=args.static_dir,
            model_name=model_name,
            calibration_info=cal_info,
        )
        server = create_server(svc, host=args.host, port=args.port)
        print(f"FinGuard serving on http://{args.host}:{args.port} (gpu={'on' if engine else 'off'})", flush=True)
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
