"""Unit tests for FinGuardEngine sentence-level rollback, Best-of-K regeneration, and fallback."""
from __future__ import annotations

import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finguard.calibration import CalibrationResult, ThresholdCalibrator
from finguard.engine import FinGuardEngine


@dataclass
class _FakeCache:
    tokens: list[int]
    recurrent_tag: int

    def get_seq_length(self) -> int:
        return len(self.tokens)


class _FakeSnap:
    def __init__(self, tokens: list[int], tag: int) -> None:
        self.tokens = list(tokens)
        self.tag = tag


class _FakeBackbone:
    def snapshot_cache(self, cache: _FakeCache) -> _FakeSnap:
        return _FakeSnap(cache.tokens, cache.recurrent_tag)

    def restore_cache(self, cache: _FakeCache, snap: _FakeSnap) -> None:
        cache.tokens = list(snap.tokens)
        cache.recurrent_tag = snap.tag


class _FakeTokenizer:
    def __init__(self, vocab: list[str]) -> None:
        self.vocab = ["<eos>"] + vocab
        self.id2s = {i: s for i, s in enumerate(self.vocab)}
        self.s2id = {s: i for i, s in enumerate(self.vocab)}

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return msgs[0]["content"]

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        ids = [self.s2id.get(w, 1) for w in text.split()]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return "".join(self.id2s.get(int(i), "") for i in ids if int(i) != 0)


class _FakeEngine(FinGuardEngine):
    """Overrides only low-level model calls while exercising full stream_answer rollback logic."""

    def __init__(self, tokenizer: _FakeTokenizer, cal: ThresholdCalibrator, script: dict) -> None:
        self.bundle = SimpleNamespace(device=torch.device("cpu"), eos_token_ids=(0,))
        self.backbone = _FakeBackbone()
        self.model = None
        self.core = None
        self.tokenizer = tokenizer
        self.device = torch.device("cpu")
        self.detector = None
        self.calibrator = cal
        self.retry_schedule = (
            {"temperature": 0.45, "top_p": 0.9, "repetition_penalty": 1.05},
            {"temperature": 0.70, "top_p": 0.9, "repetition_penalty": 1.08},
        )
        self.eos_set = {0}
        self._script = script
        self._step_ptr = 0
        self._attempt_ptr = 0
        self.prefill_calls = 0

    def _render_prompt(self, prompt: str) -> str:
        return prompt

    def _prefill_prompt(self, prompt_ids):
        self.prefill_calls += 1
        cache = _FakeCache(tokens=list(prompt_ids[0].tolist()), recurrent_tag=0)
        return cache, torch.zeros((1, 4)), 5.0

    def _lm_head_logits(self, last_h):
        seq = self._script["main_ids"]
        nxt = seq[self._step_ptr] if self._step_ptr < len(seq) else 0
        logits = torch.full((len(self.tokenizer.vocab),), -10.0)
        logits[nxt] = 10.0
        return logits

    def _step_one_token(self, cache, token_id):
        cache.tokens.append(int(token_id))
        cache.recurrent_tag = len(cache.tokens)
        self._step_ptr += 1
        return torch.zeros((1, 4))

    def _score_current_cache(self, cache):
        decoded = self.tokenizer.decode(cache.tokens[1:])
        for bad_sub in self._script["bad_substrings"]:
            if bad_sub in decoded:
                return 3.0, 8.5
        return -2.0, 8.5

    def _score_exact_prefix_causal(self, prompt_ids, prefix_generated):
        decoded = self.tokenizer.decode(prefix_generated)
        for bad_sub in self._script["bad_substrings"]:
            if bad_sub in decoded:
                return 3.0, 8.5
        return -2.0, 8.5

    def _generate_one_candidate_sentence(self, cache, ckpt, **kwargs):
        from finguard.splitter import FinancialSentenceTracker

        tr = FinancialSentenceTracker(self.tokenizer)
        _, gen, rb_ms = self._restore_checkpoint(cache, tr, ckpt)
        cand_text, cand_logit = self._script["retries"][self._attempt_ptr]
        self._attempt_ptr += 1
        for tid in self._script["retry_ids"][self._attempt_ptr - 1]:
            cache.tokens.append(tid)
            cache.recurrent_tag = len(cache.tokens)
            tr.commit_token(tid)
            gen.append(tid)
        # Advance main script cursor past original bad sentence when replacement finishes
        self._step_ptr = self._script["resume_ptr"]
        return {
            "text": cand_text,
            "logit": cand_logit,
            "probe_ms": 8.4,
            "rollback_ms": rb_ms + 0.4,
            "hit_eos": False,
            "cache_snap": self.backbone.snapshot_cache(cache),
            "last_h": torch.zeros((1, 4)),
            "tracker_snap": tr.snapshot_state(),
            "generated_ids": list(gen),
            "n_tokens": 3,
        }


class TestRollbackEngine(unittest.TestCase):
    def test_rollback_regenerates_without_reprefilling_prompt(self) -> None:
        vocab = ["Good", " one.", " Bad", " claim.", " Tail", " ok.", " Fixed", " fact.", " "]
        tok = _FakeTokenizer(vocab)
        s = tok.s2id
        cal = ThresholdCalibrator(
            CalibrationResult(
                backbone="qwen35",
                checkpoint="fake.pt",
                prior_shift=2.0,
                default_profile="balanced_fpr05",
                thresholds={"balanced_fpr05": 0.5, "conservative_fpr02": 1.5, "strict_fpr10": -0.5},
                source_stats={},
            )
        )
        script = {
            "main_ids": [s["Good"], s[" one."], s[" Bad"], s[" claim."], s[" Tail"], s[" ok."], 0],
            "bad_substrings": ["Bad claim."],
            "retries": [("Fixed fact.", -2.1)],
            "retry_ids": [[s[" Fixed"], s[" fact."]]],
            "resume_ptr": 4,
        }
        eng = _FakeEngine(tok, cal, script)
        events = list(eng.stream_answer("Q", mode="mitigate", max_new_tokens=30))
        types = [e["type"] for e in events]
        self.assertIn("hallucination_interrupted", types)
        self.assertIn("sentence_regenerated", types)
        self.assertEqual(eng.prefill_calls, 1)
        done = events[-1]
        self.assertEqual(done["type"], "done")
        self.assertEqual(done["stats"]["n_rollbacks"], 1)
        self.assertEqual(done["stats"]["n_regenerated"], 1)
        self.assertNotIn("Bad claim.", done["response_text"])
        self.assertIn("Fixed fact.", done["response_text"])
        self.assertIn("Tail ok.", done["response_text"])

    def test_all_retries_flagged_triggers_conservative_drop(self) -> None:
        vocab = ["Good", " one.", " Bad", " claim.", " Still", " bad.", " "]
        tok = _FakeTokenizer(vocab)
        s = tok.s2id
        cal = ThresholdCalibrator(
            CalibrationResult(
                backbone="qwen35",
                checkpoint="fake.pt",
                prior_shift=2.0,
                default_profile="balanced_fpr05",
                thresholds={"balanced_fpr05": 0.5, "conservative_fpr02": 1.5, "strict_fpr10": -0.5},
                source_stats={},
            )
        )
        script = {
            "main_ids": [s["Good"], s[" one."], s[" Bad"], s[" claim."], s[" "], 0],
            "bad_substrings": ["Bad claim."],
            "retries": [("Still bad.", 2.5), ("Still bad 2.", 2.8)],
            "retry_ids": [[s[" Still"], s[" bad."]], [s[" Still"], s[" bad."]]],
            "resume_ptr": 5,
        }
        eng = _FakeEngine(tok, cal, script)
        events = list(eng.stream_answer("Q", mode="mitigate", max_new_tokens=30))
        done = events[-1]
        self.assertEqual(done["stats"]["n_dropped"], 1)
        self.assertEqual(done["response_text"], "Good one.")


class _RealTrackerFakeEngine(FinGuardEngine):
    """Exercises real `_generate_one_candidate_sentence` and `snapshot_at_sentence` across multi-sentence rollback."""

    def __init__(self, tokenizer: _FakeTokenizer, cal: ThresholdCalibrator, script: dict) -> None:
        self.bundle = SimpleNamespace(device=torch.device("cpu"), eos_token_ids=(0,))
        self.backbone = _FakeBackbone()
        self.model = None
        self.core = None
        self.tokenizer = tokenizer
        self.device = torch.device("cpu")
        self.detector = None
        self.calibrator = cal
        self.retry_schedule = (
            {"temperature": 0.0, "top_p": 0.9, "repetition_penalty": 1.0},
            {"temperature": 0.0, "top_p": 0.9, "repetition_penalty": 1.0},
        )
        self.eos_set = {0}
        self._script = script
        self._active_seq: list[int] = list(script["main_ids"])
        self._seq_ptr = 0
        self._in_retry = False
        self._cache_ref: _FakeCache | None = None
        self.prefill_calls = 0

    def _render_prompt(self, prompt: str) -> str:
        return prompt

    def _prefill_prompt(self, prompt_ids):
        self.prefill_calls += 1
        cache = _FakeCache(tokens=list(prompt_ids[0].tolist()), recurrent_tag=0)
        self._cache_ref = cache
        return cache, torch.zeros((1, 4)), 5.0

    def _restore_checkpoint(self, cache, tracker, ckpt):
        self._active_seq = list(self._script["retry_ids"])
        self._seq_ptr = 0
        self._in_retry = True
        return super()._restore_checkpoint(cache, tracker, ckpt)

    def _lm_head_logits(self, last_h):
        if not self._in_retry and self._cache_ref is not None:
            decoded = self.tokenizer.decode(self._cache_ref.tokens[1:])
            if self._script.get("switch_after_substring") and self._script["switch_after_substring"] in decoded:
                if self._active_seq is not self._script["tail_ids"]:
                    self._active_seq = self._script["tail_ids"]
                    self._seq_ptr = 0
        nxt = self._active_seq[self._seq_ptr] if self._seq_ptr < len(self._active_seq) else 0
        logits = torch.full((len(self.tokenizer.vocab),), -10.0)
        logits[nxt] = 10.0
        return logits

    def _step_one_token(self, cache, token_id):
        cache.tokens.append(int(token_id))
        cache.recurrent_tag = len(cache.tokens)
        self._seq_ptr += 1
        return torch.zeros((1, 4))

    def _score_current_cache(self, cache):
        decoded = self.tokenizer.decode(cache.tokens[1:])
        for bad_sub in self._script["bad_substrings"]:
            if bad_sub in decoded:
                return 3.0, 8.5
        if self._in_retry and self._script.get("switch_after_substring") in decoded:
            self._in_retry = False
        return -2.0, 8.5

    def _score_exact_prefix_causal(self, prompt_ids, prefix_generated):
        decoded = self.tokenizer.decode(prefix_generated)
        for bad_sub in self._script["bad_substrings"]:
            if bad_sub in decoded:
                return 3.0, 8.5
        return -2.0, 8.5


class TestMultiSentenceTrackerSync(unittest.TestCase):
    def test_multi_sentence_rollback_with_real_candidate_tracker(self) -> None:
        vocab = ["Good", " one.", " Keep", " two.", " Bad", " three.", " Fixed", " Tail", " four.", " "]
        tok = _FakeTokenizer(vocab)
        s = tok.s2id
        cal = ThresholdCalibrator(
            CalibrationResult(
                backbone="qwen35",
                checkpoint="fake.pt",
                prior_shift=2.0,
                default_profile="balanced_fpr05",
                thresholds={"balanced_fpr05": 0.5, "conservative_fpr02": 1.5, "strict_fpr10": -0.5},
                source_stats={},
            )
        )
        script = {
            "main_ids": [s["Good"], s[" one."], s[" Keep"], s[" two."], s[" Bad"], s[" three."], s[" Tail"], s[" four."], 0],
            "retry_ids": [s[" Fixed"], s[" three."], s[" Tail"], s[" four."], 0],
            "tail_ids": [s[" Tail"], s[" four."], 0],
            "bad_substrings": ["Bad three."],
            "switch_after_substring": "Fixed three.",
        }
        eng = _RealTrackerFakeEngine(tok, cal, script)
        events = list(eng.stream_answer("Q", mode="mitigate", max_new_tokens=30))
        done = events[-1]
        self.assertEqual(done["type"], "done")
        texts = [x["text"] for x in done["sentences"]]
        self.assertEqual(texts, ["Good one.", "Keep two.", "Fixed three.", "Tail four."])
        self.assertEqual(len(texts), len(set(texts)))
        self.assertTrue(done["sentences"][2]["regenerated"])
        self.assertEqual(done["sentences"][2]["bad_text"], "Bad three.")
        self.assertEqual(eng.prefill_calls, 1)

    def test_non_eos_truncated_tail_stub_discarded(self) -> None:
        vocab = ["Good", " one.", " Tail", " stub"]
        tok = _FakeTokenizer(vocab)
        s = tok.s2id
        cal = ThresholdCalibrator(
            CalibrationResult(
                backbone="qwen35",
                checkpoint="fake.pt",
                prior_shift=2.0,
                default_profile="balanced_fpr05",
                thresholds={"balanced_fpr05": 0.5, "conservative_fpr02": 1.5, "strict_fpr10": -0.5},
                source_stats={},
            )
        )
        script = {
            "main_ids": [s["Good"], s[" one."], s[" Tail"], s[" stub"]],
            "retry_ids": [],
            "tail_ids": [],
            "bad_substrings": [],
            "switch_after_substring": "",
        }
        eng = _RealTrackerFakeEngine(tok, cal, script)
        done = eng.generate("Q", mode="detect_only", max_new_tokens=4)
        texts = [x["text"] for x in done["sentences"]]
        self.assertEqual(texts, ["Good one."])


if __name__ == "__main__":
    unittest.main()
