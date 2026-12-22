"""FinGuard real-time streaming generation engine with sentence-level KV/GDN cache rollback.

Architecture:
- Reuses ProbeTok's frozen decoder + single learned probe token (zero extra detector model VRAM).
- Yields real-time events (`token`, `sentence_scored`, `hallucination_interrupted`,
  `sentence_regenerated`, `sentence_dropped`, `done`) instead of blocking until full completion.
- Maintains exact sentence-boundary snapshots of both attention KV length and hybrid recurrent
  Gated-DeltaNet states (`conv_states` / `recurrent_states`) so regenerating a flagged sentence
  rolls back in milliseconds without re-prefilling the long 10-K prompt.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any, Iterator, Sequence

import torch
import torch.nn.functional as F

from .calibration import CalibrationResult, ThresholdCalibrator, calibrated_prob
from .splitter import FinancialSentenceTracker


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _has_terminal_punct(text: str) -> bool:
    return bool(text.rstrip(" \"')]}*_").endswith((".", "!", "?")))


def _sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float = 0.0,
    top_p: float = 0.9,
    repetition_penalty: float = 1.0,
    seen_token_ids: Sequence[int] | None = None,
    generator: torch.Generator | None = None,
) -> int:
    scores = logits.float().clone()
    if repetition_penalty != 1.0 and seen_token_ids:
        uniq = torch.tensor(sorted({int(t) for t in seen_token_ids}), device=scores.device, dtype=torch.long)
        uniq = uniq[(uniq >= 0) & (uniq < scores.numel())]
        if uniq.numel() > 0:
            vals = scores.index_select(0, uniq)
            vals = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
            scores.index_copy_(0, uniq, vals)
    if temperature <= 0.0:
        return int(scores.argmax().item())
    scores = scores / max(float(temperature), 1e-5)
    probs = F.softmax(scores, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_probs, dim=-1)
        remove = cdf > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        denom = sorted_probs.sum()
        if float(denom.item()) > 0.0:
            sorted_probs = sorted_probs / denom
            picked = torch.multinomial(sorted_probs, num_samples=1, generator=generator)
            return int(sorted_idx.gather(-1, picked).item())
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


@dataclass
class SentenceCheckpoint:
    """Exact decoder state right after a verified supported sentence (or prompt end)."""

    cache_snap: Any
    last_h: torch.Tensor
    tracker_snap: dict[str, Any]
    generated_ids: list[int]
    n_prompt: int


class FinGuardEngine:
    """Streaming RAG generator with real-time ProbeTok scoring and sentence-level rollback."""

    SAFE_FALLBACK_SENTENCE = (
        "Based on the retrieved SEC filing excerpts, the specific details required to verify this claim are not disclosed."
    )

    DEFAULT_RETRY_SCHEDULE: tuple[dict[str, float], ...] = (
        {"temperature": 0.45, "top_p": 0.90, "repetition_penalty": 1.06},
        {"temperature": 0.70, "top_p": 0.90, "repetition_penalty": 1.08},
        {"temperature": 0.85, "top_p": 0.92, "repetition_penalty": 1.10},
    )

    def __init__(
        self,
        bundle: Any,
        detector: Any,
        calibrator: ThresholdCalibrator | CalibrationResult,
        *,
        prefill_chunk: int = 512,
        retry_schedule: Sequence[dict[str, float]] | None = None,
    ) -> None:
        from probetok.online import OnlineDetectorSession

        self.bundle = bundle
        self.backbone = bundle.backbone
        self.model = bundle.model
        self.core = bundle.core
        self.tokenizer = bundle.tokenizer
        self.device = bundle.device
        self.detector = detector.to(self.device).eval()
        self.session = OnlineDetectorSession(bundle)
        self.calibrator = calibrator if isinstance(calibrator, ThresholdCalibrator) else ThresholdCalibrator(calibrator)
        self.prefill_chunk = max(int(prefill_chunk), 1)
        self.retry_schedule = tuple(retry_schedule) if retry_schedule is not None else self.DEFAULT_RETRY_SCHEDULE
        self.eos_set = {int(x) for x in getattr(bundle, "eos_token_ids", ())}

    def _lm_head_logits(self, last_h: torch.Tensor) -> torch.Tensor:
        from probetok.backbones.base import autocast

        lm_head = self.model.get_output_embeddings()
        if lm_head is None:
            raise RuntimeError("Backbone model lacks output lm_head")
        with autocast(self.device):
            out = lm_head(last_h)
        return out[0].float()

    def _prefill_prompt(self, prompt_ids: torch.Tensor) -> tuple[Any, torch.Tensor, float]:
        from probetok.backbones.base import autocast

        cache = self.session._new_cache()
        ids = prompt_ids.to(device=self.device, dtype=torch.long)
        total = int(ids.size(1))
        last_h: torch.Tensor | None = None
        _sync_if_cuda(self.device)
        t0 = time.perf_counter()
        with torch.no_grad(), autocast(self.device):
            for start in range(0, total, self.prefill_chunk):
                piece = ids[:, start : start + self.prefill_chunk]
                pos = torch.arange(start, start + piece.size(1), device=self.device)
                kw = self.backbone.core_kwargs(
                    self.core, cache, input_ids=piece, position_ids=pos.unsqueeze(0), cache_position=pos
                )
                out = self.core(**kw)
                cache = out.past_key_values
                last_h = out.last_hidden_state[:, -1, :].detach()
        _sync_if_cuda(self.device)
        assert last_h is not None
        return cache, last_h, (time.perf_counter() - t0) * 1000.0

    def _step_one_token(self, cache: Any, token_id: int) -> torch.Tensor:
        from probetok.backbones.base import autocast
        from probetok.cache import cache_seq_len

        n_ctx = cache_seq_len(cache)
        t_in = torch.tensor([[int(token_id)]], device=self.device, dtype=torch.long)
        p_in = torch.tensor([[n_ctx]], device=self.device, dtype=torch.long)
        with torch.no_grad(), autocast(self.device):
            out = self.core(
                **self.backbone.core_kwargs(
                    self.core, cache, input_ids=t_in, position_ids=p_in, cache_position=p_in.view(-1)
                )
            )
            return out.last_hidden_state[:, -1, :].detach()

    def _make_checkpoint(
        self,
        cache: Any,
        last_h: torch.Tensor,
        tracker: FinancialSentenceTracker,
        generated: list[int],
        n_prompt: int,
    ) -> SentenceCheckpoint:
        snap = self.backbone.snapshot_cache(cache)
        return SentenceCheckpoint(
            cache_snap=snap,
            last_h=last_h.detach().clone(),
            tracker_snap=tracker.snapshot_state(),
            generated_ids=list(generated),
            n_prompt=int(n_prompt),
        )

    def _restore_checkpoint(
        self,
        cache: Any,
        tracker: FinancialSentenceTracker,
        ckpt: SentenceCheckpoint,
    ) -> tuple[torch.Tensor, list[int], float]:
        _sync_if_cuda(self.device)
        t0 = time.perf_counter()
        self.backbone.restore_cache(cache, ckpt.cache_snap)
        tracker.restore_state(ckpt.tracker_snap)
        last_h = ckpt.last_h.detach().clone()
        generated = list(ckpt.generated_ids)
        _sync_if_cuda(self.device)
        return last_h, generated, (time.perf_counter() - t0) * 1000.0

    def _score_current_cache(self, cache: Any) -> tuple[float, float]:
        _sync_if_cuda(self.device)
        t0 = time.perf_counter()
        lg = float(self.session.check_sentence_separate(cache, self.detector, restore=True))
        _sync_if_cuda(self.device)
        return lg, (time.perf_counter() - t0) * 1000.0

    def _score_exact_prefix_causal(self, prompt_ids: torch.Tensor, prefix_generated: Sequence[int]) -> tuple[float, float]:
        _sync_if_cuda(self.device)
        t0 = time.perf_counter()
        lg = float(self.session._score_exact_prefix_causal(prompt_ids, prefix_generated, self.detector))
        _sync_if_cuda(self.device)
        return lg, (time.perf_counter() - t0) * 1000.0

    def _append_exact_sentence_to_cache(
        self,
        cache: Any,
        tracker: FinancialSentenceTracker,
        generated: list[int],
        sent_text: str,
        lead_space: bool,
    ) -> tuple[torch.Tensor, list[int]]:
        """Encode and feed a replacement text into the cache so decoding stays consistent."""
        piece = (" " + sent_text) if lead_space else sent_text
        tok_ids = self.tokenizer(piece, add_special_tokens=False)["input_ids"]
        last_h: torch.Tensor | None = None
        for tid in tok_ids:
            last_h = self._step_one_token(cache, int(tid))
            tracker.commit_token(int(tid))
            generated.append(int(tid))
        assert last_h is not None
        return last_h, generated

    def _generate_one_candidate_sentence(
        self,
        cache: Any,
        ckpt: SentenceCheckpoint,
        *,
        max_sent_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        seed: int,
    ) -> dict[str, Any]:
        """Restore `ckpt` and decode exactly one sentence, scoring it strictly causally."""
        tmp_tracker = FinancialSentenceTracker(self.tokenizer)
        last_h, generated, rollback_ms = self._restore_checkpoint(cache, tmp_tracker, ckpt)
        start_sent_count = len(tmp_tracker.confirmed)
        start_gen_len = len(generated)

        gen_rng = torch.Generator(device=self.device.type if self.device.type == "cuda" else "cpu")
        gen_rng.manual_seed(int(seed))

        cand_tokens: list[int] = []
        hit_eos = False
        cand_snaps: dict[int, tuple[Any, torch.Tensor, dict[str, Any], list[int]]] = {}

        for _ in range(int(max_sent_tokens)):
            logits = self._lm_head_logits(last_h)
            next_tok = _sample_next_token(
                logits,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                seen_token_ids=generated[-64:],
                generator=gen_rng,
            )
            if next_tok in self.eos_set:
                hit_eos = True
                break
            _, _, newly = tmp_tracker.step_peek(next_tok)
            if newly:
                # Confirm boundary at tok_end of newly[0] and sync tracker snapshot through it
                cand_sent = newly[0]
                t_end = int(cand_sent["tok_end"])
                if t_end == len(generated) - 1:
                    lg, probe_ms = self._score_current_cache(cache)
                    synced_tr = tmp_tracker.snapshot_at_sentence(tmp_tracker.snapshot_state(), cand_sent)
                    return {
                        "text": str(cand_sent["text"]),
                        "logit": lg,
                        "probe_ms": probe_ms,
                        "rollback_ms": rollback_ms,
                        "hit_eos": False,
                        "cache_snap": self.backbone.snapshot_cache(cache),
                        "last_h": last_h.detach().clone(),
                        "tracker_snap": synced_tr,
                        "generated_ids": list(generated),
                        "n_tokens": len(cand_tokens),
                    }
                if t_end in cand_snaps:
                    c_snap, c_h, c_tr, c_gen = cand_snaps[t_end]
                    self.backbone.restore_cache(cache, c_snap)
                    lg, probe_ms = self._score_current_cache(cache)
                    synced_tr = tmp_tracker.snapshot_at_sentence(c_tr, cand_sent)
                    return {
                        "text": str(cand_sent["text"]),
                        "logit": lg,
                        "probe_ms": probe_ms,
                        "rollback_ms": rollback_ms,
                        "hit_eos": False,
                        "cache_snap": c_snap,
                        "last_h": c_h,
                        "tracker_snap": synced_tr,
                        "generated_ids": c_gen,
                        "n_tokens": len(c_gen) - start_gen_len,
                    }
                # Fallback if boundary confirmed older than ring buffer
                break
            last_h = self._step_one_token(cache, next_tok)
            tmp_tracker.commit_token(next_tok)
            generated.append(next_tok)
            cand_tokens.append(next_tok)
            tok_pos = len(generated) - 1
            cand_snaps[tok_pos] = (
                self.backbone.snapshot_cache(cache),
                last_h.detach().clone(),
                tmp_tracker.snapshot_state(),
                list(generated),
            )
            stale = [k for k in cand_snaps if k < tok_pos - 6]
            for k in stale:
                del cand_snaps[k]

        tail = tmp_tracker.finish()
        if tail and (hit_eos or _has_terminal_punct(str(tail[0]["text"]))):
            cand_sent = tail[0]
            lg, probe_ms = self._score_current_cache(cache)
            synced_tr = tmp_tracker.snapshot_at_sentence(tmp_tracker.snapshot_state(), cand_sent)
            return {
                "text": str(cand_sent["text"]),
                "logit": lg,
                "probe_ms": probe_ms,
                "rollback_ms": rollback_ms,
                "hit_eos": hit_eos,
                "cache_snap": self.backbone.snapshot_cache(cache),
                "last_h": last_h.detach().clone(),
                "tracker_snap": synced_tr,
                "generated_ids": list(generated),
                "n_tokens": len(cand_tokens),
            }
        # Empty or runaway unpunctuated candidate fallback
        return {
            "text": "",
            "logit": float("inf"),
            "probe_ms": 0.0,
            "rollback_ms": rollback_ms,
            "hit_eos": hit_eos,
            "cache_snap": ckpt.cache_snap,
            "last_h": ckpt.last_h,
            "tracker_snap": ckpt.tracker_snap,
            "generated_ids": list(ckpt.generated_ids),
            "n_tokens": len(generated) - start_gen_len,
            "empty": start_sent_count == len(tmp_tracker.confirmed),
        }

    def _render_prompt(self, prompt: str) -> str:
        from probetok.data import render_chat_prompt

        return render_chat_prompt(self.tokenizer, prompt)

    def stream_answer(
        self,
        prompt: str,
        *,
        mode: str = "mitigate",
        max_new_tokens: int = 240,
        max_sent_tokens: int = 96,
        threshold: float | None = None,
        seed: int = 42,
        emit_tokens: bool = True,
    ) -> Iterator[dict[str, Any]]:
        """Yield live events while generating, scoring each sentence, and rolling back on risk."""
        if mode not in ("detect_only", "mitigate", "plain"):
            raise ValueError(f"Unknown mode {mode!r}; expected 'detect_only', 'mitigate', or 'plain'")

        thr = float(self.calibrator.threshold if threshold is None else threshold)
        prior_shift = float(self.calibrator.result.prior_shift)

        prompt_text = self._render_prompt(prompt)
        prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt")["input_ids"]
        n_prompt = int(prompt_ids.size(1))

        cache, last_h, prefill_ms = self._prefill_prompt(prompt_ids)
        tracker = FinancialSentenceTracker(self.tokenizer)
        generated: list[int] = []
        final_sentences: list[dict[str, Any]] = []
        events_trace: list[dict[str, Any]] = []

        last_green_ckpt = self._make_checkpoint(cache, last_h, tracker, generated, n_prompt)
        total_probe_ms = 0.0
        total_rollback_ms = 0.0
        n_probe_calls = 0
        n_rollbacks = 0
        n_regenerated = 0
        n_dropped = 0
        t_total_0 = time.perf_counter()

        # Store per-token pre-step cache snapshots only when inside the current unconfirmed sentence
        # (lightweight copy of last few positions enables exact rollback without re-prefilling prompt)
        probe_by_tok: dict[int, tuple[float, float]] = {}
        pre_step_snaps: dict[int, tuple[Any, torch.Tensor, dict[str, Any], list[int]]] = {}

        def _capture_step_snap(tok_pos: int, cur_cache: Any, cur_h: torch.Tensor, cur_tracker: FinancialSentenceTracker, cur_gen: list[int]) -> None:
            if mode == "mitigate":
                pre_step_snaps[tok_pos] = (
                    self.backbone.snapshot_cache(cur_cache),
                    cur_h.detach().clone(),
                    cur_tracker.snapshot_state(),
                    list(cur_gen),
                )
                _trim_old_snaps(tok_pos - 6)

        def _trim_old_snaps(min_keep_tok: int) -> None:
            stale = [k for k in pre_step_snaps if k < min_keep_tok]
            for k in stale:
                del pre_step_snaps[k]

        def _process_confirmed_sentence(
            sent_rec: dict[str, Any],
            *,
            prev_tok_idx: int,
            is_tail: bool = False,
        ) -> Iterator[tuple[str, Any]]:
            nonlocal cache, last_h, generated, last_green_ckpt
            nonlocal total_probe_ms, total_rollback_ms, n_probe_calls, n_rollbacks, n_regenerated, n_dropped

            sent_text = str(sent_rec["text"]).strip()
            t_end = int(sent_rec["tok_end"])
            sent_idx = len(final_sentences)

            if mode == "plain":
                entry = {"sent_index": sent_idx, "text": sent_text, "logit": None, "calibrated_prob": None, "flagged": False, "probe_ms": 0.0, "regenerated": False}
                final_sentences.append(entry)
                yield ("event", {"type": "sentence_scored", **entry})
                yield ("action", "continue")
                return

            if t_end in probe_by_tok:
                lg, p_ms = probe_by_tok[t_end]
            elif t_end == prev_tok_idx:
                lg, p_ms = self._score_current_cache(cache)
                probe_by_tok[t_end] = (lg, p_ms)
                n_probe_calls += 1
                total_probe_ms += p_ms
            else:
                lg, p_ms = self._score_exact_prefix_causal(prompt_ids, generated[: t_end + 1])
                probe_by_tok[t_end] = (lg, p_ms)
                n_probe_calls += 1
                total_probe_ms += p_ms

            prob = calibrated_prob(lg, prior_shift)
            flagged = bool(lg >= thr)
            scored_ev = {
                "type": "sentence_scored",
                "sent_index": sent_idx,
                "text": sent_text,
                "logit": round(lg, 6),
                "calibrated_prob": round(prob, 6),
                "threshold": round(thr, 6),
                "flagged": flagged,
                "probe_ms": round(p_ms, 3),
                "regenerated": False,
            }
            yield ("event", scored_ev)

            if not flagged or mode == "detect_only":
                entry = {k: v for k, v in scored_ev.items() if k != "type"}
                final_sentences.append(entry)
                if mode == "mitigate" and not flagged:
                    if t_end in pre_step_snaps:
                        s_snap, s_h, s_tr, s_gen = pre_step_snaps[t_end]
                        synced_tr = tracker.snapshot_at_sentence(s_tr, sent_rec)
                        last_green_ckpt = SentenceCheckpoint(
                            cache_snap=s_snap, last_h=s_h, tracker_snap=synced_tr, generated_ids=s_gen, n_prompt=n_prompt
                        )
                    else:
                        last_green_ckpt = self._make_checkpoint(cache, last_h, tracker, generated, n_prompt)
                    _trim_old_snaps(t_end + 1)
                yield ("action", "continue")
                return

            # Mitigation path: exact rollback to last verified green checkpoint + Best-of-K probe-gated resampling
            n_rollbacks += 1
            bad_norm = sent_text.lower().strip()
            yield (
                "event",
                {
                    "type": "hallucination_interrupted",
                    "sent_index": sent_idx,
                    "bad_text": sent_text,
                    "logit": round(lg, 6),
                    "calibrated_prob": round(prob, 6),
                    "probe_ms": round(p_ms, 3),
                },
            )

            accepted = None
            prior_norms = {str(s["text"]).lower().strip() for s in final_sentences}
            attempts_meta: list[dict[str, Any]] = []
            for att_i, sched in enumerate(self.retry_schedule, start=1):
                cand = self._generate_one_candidate_sentence(
                    cache,
                    last_green_ckpt,
                    max_sent_tokens=max_sent_tokens,
                    temperature=float(sched["temperature"]),
                    top_p=float(sched["top_p"]),
                    repetition_penalty=float(sched["repetition_penalty"]),
                    seed=seed + sent_idx * 31 + att_i * 7,
                )
                total_rollback_ms += float(cand["rollback_ms"])
                total_probe_ms += float(cand["probe_ms"])
                n_probe_calls += 1
                c_text = str(cand["text"]).strip()
                c_lg = float(cand["logit"])
                c_prob = calibrated_prob(c_lg, prior_shift) if c_lg != float("inf") else 1.0
                c_norm = c_text.lower().strip()
                c_ok = bool(c_text) and (c_lg < thr) and (c_norm != bad_norm) and (c_norm not in prior_norms)
                attempts_meta.append(
                    {
                        "attempt": att_i,
                        "text": c_text,
                        "logit": None if c_lg == float("inf") else round(c_lg, 6),
                        "calibrated_prob": round(c_prob, 6),
                        "passed": c_ok,
                        "rollback_ms": round(float(cand["rollback_ms"]), 3),
                        "probe_ms": round(float(cand["probe_ms"]), 3),
                    }
                )
                if c_ok:
                    accepted = (att_i, cand, c_lg, c_prob)
                    break

            if accepted is not None:
                att_i, cand, c_lg, c_prob = accepted
                n_regenerated += 1
                self.backbone.restore_cache(cache, cand["cache_snap"])
                tracker.restore_state(cand["tracker_snap"])
                last_h = cand["last_h"].detach().clone()
                generated = list(cand["generated_ids"])
                last_green_ckpt = self._make_checkpoint(cache, last_h, tracker, generated, n_prompt)
                pre_step_snaps.clear()
                probe_by_tok.clear()

                entry = {
                    "sent_index": sent_idx,
                    "text": str(cand["text"]).strip(),
                    "bad_text": sent_text,
                    "bad_logit": round(lg, 6),
                    "logit": round(c_lg, 6),
                    "calibrated_prob": round(c_prob, 6),
                    "threshold": round(thr, 6),
                    "flagged": False,
                    "probe_ms": round(float(cand["probe_ms"]), 3),
                    "rollback_ms": round(float(cand["rollback_ms"]), 3),
                    "regenerated": True,
                    "attempt": att_i,
                    "attempts": attempts_meta,
                }
                final_sentences.append(entry)
                yield ("event", {"type": "sentence_regenerated", **entry})
                yield ("action", "stop" if cand.get("hit_eos") else "continue")
                return

            # All K resampled candidates remained flagged -> conservative abstain / drop unsupported extrapolation
            n_dropped += 1
            last_h, generated, rb_ms = self._restore_checkpoint(cache, tracker, last_green_ckpt)
            total_rollback_ms += rb_ms
            pre_step_snaps.clear()
            probe_by_tok.clear()

            if not final_sentences:
                fallback_text = self.SAFE_FALLBACK_SENTENCE
                final_sentences.append(
                    {
                        "sent_index": sent_idx,
                        "text": fallback_text,
                        "bad_text": sent_text,
                        "bad_logit": round(lg, 6),
                        "logit": None,
                        "calibrated_prob": None,
                        "flagged": False,
                        "probe_ms": 0.0,
                        "regenerated": False,
                        "dropped": True,
                        "abstained": True,
                        "attempts": attempts_meta,
                    }
                )
                yield (
                    "event",
                    {
                        "type": "sentence_dropped",
                        "sent_index": sent_idx,
                        "bad_text": sent_text,
                        "fallback_text": fallback_text,
                        "abstained": True,
                        "attempts": attempts_meta,
                    },
                )
            else:
                yield (
                    "event",
                    {
                        "type": "sentence_dropped",
                        "sent_index": sent_idx,
                        "bad_text": sent_text,
                        "fallback_text": None,
                        "abstained": False,
                        "attempts": attempts_meta,
                    },
                )
            yield ("action", "stop")

        steps = 0
        stopped_early = False
        hit_eos = False
        while steps < int(max_new_tokens):
            logits = self._lm_head_logits(last_h)
            next_tok = _sample_next_token(logits, temperature=0.0)
            if next_tok in self.eos_set:
                hit_eos = True
                break

            should_probe, prev_idx, newly = tracker.step_peek(next_tok)
            if mode != "plain" and should_probe and prev_idx is not None and prev_idx not in probe_by_tok:
                lg_now, p_ms = self._score_current_cache(cache)
                probe_by_tok[prev_idx] = (lg_now, p_ms)
                n_probe_calls += 1
                total_probe_ms += p_ms

            if newly:
                action = "continue"
                was_regen = False
                for sent_rec in newly:
                    for kind, payload in _process_confirmed_sentence(
                        sent_rec, prev_tok_idx=int(prev_idx) if prev_idx is not None else -1, is_tail=False
                    ):
                        if kind == "event":
                            events_trace.append(payload)
                            if payload.get("type") == "sentence_regenerated":
                                was_regen = True
                            yield payload
                        else:
                            action = payload
                    if action == "stop":
                        stopped_early = True
                        break
                if stopped_early:
                    break
                # If a sentence was regenerated, re-sample the next token from the updated checkpoint state
                if was_regen:
                    steps += 1
                    continue

            last_h = self._step_one_token(cache, next_tok)
            tracker.commit_token(next_tok)
            generated.append(next_tok)
            tok_pos = len(generated) - 1
            if mode == "mitigate":
                _capture_step_snap(tok_pos, cache, last_h, tracker, generated)
            steps += 1
            if emit_tokens:
                piece_text = self.tokenizer.decode([next_tok], skip_special_tokens=True)
                yield {"type": "token", "text": piece_text, "sent_index": len(final_sentences)}

        if not stopped_early:
            tail = tracker.finish()
            for sent_rec in tail:
                if not hit_eos and len(final_sentences) >= 1 and not _has_terminal_punct(str(sent_rec["text"])):
                    continue
                action = "continue"
                for kind, payload in _process_confirmed_sentence(
                    sent_rec, prev_tok_idx=len(generated) - 1, is_tail=True
                ):
                    if kind == "event":
                        events_trace.append(payload)
                        yield payload
                    else:
                        action = payload
                if action == "stop":
                    break

        _sync_if_cuda(self.device)
        total_ms = (time.perf_counter() - t_total_0) * 1000.0 + prefill_ms
        del cache

        final_response = " ".join(s["text"] for s in final_sentences).strip()
        done_ev = {
            "type": "done",
            "mode": mode,
            "response_text": final_response,
            "sentences": final_sentences,
            "stats": {
                "n_prompt_tokens": n_prompt,
                "n_generated_tokens": len(generated),
                "n_sentences": len(final_sentences),
                "n_probe_calls": n_probe_calls,
                "n_rollbacks": n_rollbacks,
                "n_regenerated": n_regenerated,
                "n_dropped": n_dropped,
                "prefill_ms": round(prefill_ms, 2),
                "total_probe_ms": round(total_probe_ms, 2),
                "mean_probe_ms": round(total_probe_ms / max(n_probe_calls, 1), 2),
                "total_rollback_ms": round(total_rollback_ms, 2),
                "total_ms": round(total_ms, 2),
                "threshold": round(thr, 6),
                "profile": self.calibrator.profile,
            },
        }
        yield done_ev

    def generate(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        """Run `stream_answer` to completion and return the final summary dict."""
        result: dict[str, Any] | None = None
        for ev in self.stream_answer(prompt, emit_tokens=False, **kwargs):
            if ev["type"] == "done":
                result = ev
        assert result is not None
        return result

    def verify_external_response(
        self,
        prompt: str,
        response: str,
        *,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """Score an external or closed-source LLM response sentence by sentence using the frozen host LLM."""
        from probetok.data import attach_tokens
        from probetok.train import score_dataset

        thr = float(self.calibrator.threshold if threshold is None else threshold)
        prior_shift = float(self.calibrator.result.prior_shift)
        sents = split_for_external(response)
        if not sents:
            return {"sentences": [], "response_flagged": False, "n_flagged": 0, "total_ms": 0.0}

        rec = {
            "global_index": 0,
            "split": "test",
            "prompt": prompt,
            "response": response,
            "sentences": [
                {"sent_index": idx, "start": s["start"], "end": s["end"], "text": s["text"]}
                for idx, s in enumerate(sents)
            ],
        }
        sample = attach_tokens(rec, self.tokenizer, require_labels=False, strict=False, pin_memory=False)
        if sample is None:
            return {"sentences": [], "response_flagged": False, "n_flagged": 0, "total_ms": 0.0}

        _sync_if_cuda(self.device)
        t0 = time.perf_counter()
        preds = score_dataset(self.bundle, self.detector, [sample], mode="packed", truncate_readout=True)
        _sync_if_cuda(self.device)
        total_ms = (time.perf_counter() - t0) * 1000.0

        out_sents = []
        n_flagged = 0
        for s in preds[0]["sents"]:
            lg = float(s["logit"])
            flagged = bool(lg >= thr)
            if flagged:
                n_flagged += 1
            out_sents.append(
                {
                    "sent_index": int(s["sent_index"]),
                    "text": str(s["text"]),
                    "logit": round(lg, 6),
                    "calibrated_prob": round(calibrated_prob(lg, prior_shift), 6),
                    "threshold": round(thr, 6),
                    "flagged": flagged,
                }
            )
        return {
            "sentences": out_sents,
            "response_flagged": n_flagged > 0,
            "n_flagged": n_flagged,
            "total_ms": round(total_ms, 2),
        }


def split_for_external(response: str) -> list[dict[str, Any]]:
    from .splitter import split_financial_sentences

    return split_financial_sentences(response)
