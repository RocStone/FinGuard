"""High-level Python SDK for local deployment and large-scale batch calling of FinGuard."""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Sequence

from .calibration import CalibrationResult, ThresholdCalibrator, calibrate_corpus_method_a
from .retriever import FinancialHybridRetriever, RetrievedDocument, format_rag_prompt

if TYPE_CHECKING:
    from .engine import FinGuardEngine


def _default_probetok_repo() -> Path:
    env = os.environ.get("PROBETOK_REPO")
    if env:
        return Path(env)
    repo_root = Path(__file__).resolve().parents[1]
    for name in ("ProbeTok", "ProbeTok-ICLR-2027-Code"):
        cand = repo_root.parent / name
        if cand.is_dir():
            return cand
    spec = importlib.util.find_spec("probetok")
    if spec is not None and spec.origin is not None:
        origin_parent = Path(spec.origin).resolve().parents[1]
        if origin_parent.is_dir():
            return origin_parent
    return repo_root.parent / "ProbeTok"


class FinGuardPipeline:
    """Reusable pipeline bundling adaptive neural hybrid retrieval, ProbeTok-sel scoring, and rollback mitigation."""

    def __init__(
        self,
        retriever: FinancialHybridRetriever,
        engine: FinGuardEngine,
        calibration: CalibrationResult,
    ) -> None:
        self.retriever = retriever
        self.engine = engine
        self.calibration = calibration

    @classmethod
    def from_pretrained(
        cls,
        corpus_path: str | Path,
        *,
        backbone: str = "qwen35",
        checkpoint: str | Path | None = None,
        calibration_path: str | Path | None = None,
        profile: str | None = None,
        probetok_repo: str | Path | None = None,
        device: str = "cuda",
        retriever_device: str = "cpu",
        enable_neural_retrieval: bool | None = None,
        local_files_only: bool = False,
        reserve_gb: float = 1.5,
    ) -> "FinGuardPipeline":
        pt_repo = Path(probetok_repo) if probetok_repo is not None else _default_probetok_repo()
        if pt_repo.is_dir() and str(pt_repo) not in sys.path:
            sys.path.insert(0, str(pt_repo))

        import torch
        from probetok.backbones import get_backbone
        from probetok.detector import load_checkpoint

        from .engine import FinGuardEngine

        retriever = FinancialHybridRetriever.from_jsonl(
            corpus_path,
            enable_neural=enable_neural_retrieval,
            retriever_device=retriever_device,
            local_files_only=local_files_only,
        )
        if calibration_path is not None and Path(calibration_path).is_file():
            cal = CalibrationResult.load(calibration_path)
        else:
            cal = CalibrationResult.builtin(backbone)

        ckpt_path = Path(checkpoint) if checkpoint is not None else (pt_repo / "checkpoints/expanded_sel" / f"rt-{backbone}_i101.pt")
        bundle = get_backbone(backbone).load(device=device, local_files_only=local_files_only)
        if reserve_gb > 0 and torch.cuda.is_available():
            buf = torch.empty(int(reserve_gb * (1 << 30)), dtype=torch.uint8, device="cuda")
            del buf
        det, _ = load_checkpoint(ckpt_path)
        engine = FinGuardEngine(bundle, det, ThresholdCalibrator(cal, profile=profile))
        return cls(retriever, engine, cal)

    def _resolve_threshold(self, profile: str | None = None, threshold: float | None = None) -> float:
        if threshold is not None:
            return float(threshold)
        if profile is not None:
            return float(self.calibration.thresholds[profile])
        return float(self.engine.calibrator.threshold)

    def retrieve(
        self,
        question: str,
        *,
        top_k: int | None = None,
        min_k: int = 3,
        max_k: int = 10,
        mode: str = "hybrid",
    ) -> list[RetrievedDocument]:
        return self.retriever.retrieve(question, top_k=top_k, mode=mode, min_k=min_k, max_k=max_k)

    def stream(
        self,
        question: str,
        *,
        mode: str = "mitigate",
        top_k: int | None = None,
        min_k: int = 3,
        max_k: int = 10,
        max_new_tokens: int = 240,
        profile: str | None = None,
        threshold: float | None = None,
        seed: int = 42,
        emit_tokens: bool = True,
    ) -> Iterator[dict[str, Any]]:
        docs = self.retrieve(question, top_k=top_k, min_k=min_k, max_k=max_k)
        yield {"type": "retrieval", "question": question, "documents": [d.to_dict() for d in docs]}
        prompt = format_rag_prompt(question, docs)
        thr = self._resolve_threshold(profile=profile, threshold=threshold)
        for ev in self.engine.stream_answer(
            prompt,
            mode=mode,
            max_new_tokens=max_new_tokens,
            threshold=thr,
            seed=seed,
            emit_tokens=emit_tokens,
        ):
            yield ev

    def ask(
        self,
        question: str,
        *,
        mode: str = "mitigate",
        top_k: int | None = None,
        min_k: int = 3,
        max_k: int = 10,
        max_new_tokens: int = 240,
        profile: str | None = None,
        threshold: float | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        docs: list[dict[str, Any]] = []
        done: dict[str, Any] | None = None
        for ev in self.stream(
            question,
            mode=mode,
            top_k=top_k,
            min_k=min_k,
            max_k=max_k,
            max_new_tokens=max_new_tokens,
            profile=profile,
            threshold=threshold,
            seed=seed,
            emit_tokens=False,
        ):
            if ev["type"] == "retrieval":
                docs = ev["documents"]
            elif ev["type"] == "done":
                done = ev
        assert done is not None
        return {"question": question, "documents": docs, **done}

    def ask_batch(
        self,
        questions: Sequence[str],
        *,
        mode: str = "mitigate",
        top_k: int | None = None,
        min_k: int = 3,
        max_k: int = 10,
        max_new_tokens: int = 240,
        profile: str | None = None,
        threshold: float | None = None,
        seed: int = 42,
    ) -> list[dict[str, Any]]:
        return [
            self.ask(
                q,
                mode=mode,
                top_k=top_k,
                min_k=min_k,
                max_k=max_k,
                max_new_tokens=max_new_tokens,
                profile=profile,
                threshold=threshold,
                seed=seed + i,
            )
            for i, q in enumerate(questions)
        ]

    def verify(
        self,
        question: str,
        response: str,
        *,
        top_k: int | None = None,
        min_k: int = 3,
        max_k: int = 10,
        profile: str | None = None,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        docs = self.retrieve(question, top_k=top_k, min_k=min_k, max_k=max_k)
        prompt = format_rag_prompt(question, docs)
        thr = self._resolve_threshold(profile=profile, threshold=threshold)
        out = self.engine.verify_external_response(prompt, response, threshold=thr)
        return {"question": question, "documents": [d.to_dict() for d in docs], **out}

    def verify_batch(
        self,
        items: Sequence[dict[str, str]],
        *,
        top_k: int | None = None,
        min_k: int = 3,
        max_k: int = 10,
        profile: str | None = None,
        threshold: float | None = None,
    ) -> list[dict[str, Any]]:
        return [
            self.verify(
                str(it["question"]),
                str(it["response"]),
                top_k=top_k,
                min_k=min_k,
                max_k=max_k,
                profile=profile,
                threshold=threshold,
            )
            for it in items
        ]

    def calibrate_corpus(
        self,
        chunks: Sequence[dict[str, Any]] | None = None,
        *,
        n_anchors: int = 100,
        seed: int = 42,
        save_path: str | Path | None = None,
    ) -> CalibrationResult:
        res = calibrate_corpus_method_a(
            self.engine.bundle,
            self.engine.detector,
            self.retriever.chunks if chunks is None else chunks,
            backbone=self.calibration.backbone,
            checkpoint_label=self.calibration.checkpoint,
            source_cal=self.calibration.source_stats,
            n_anchors=n_anchors,
            seed=seed,
        )
        self.calibration = res
        self.engine.calibrator = ThresholdCalibrator(res, profile=self.engine.calibrator.profile)
        if save_path is not None:
            res.save(save_path)
        return res
