"""Two-step label-free threshold calibration for ProbeTok in target RAG domains.

Step 1 (Source-domain prior shift + fixed-FPR QA threshold):
    Uses the RAGTruth validation split restricted to QA responses (`split == "val"` and
    `task_type == "QA"`). Computes exact negative-sentence quantile thresholds corresponding
    to 2% (conservative), 5% (balanced default), and 10% (strict) false-positive rates, plus
    the parameter-free class-weight prior shift `log(n_neg / n_pos)`.

Step 2 (Target-domain label-free 10-K anchor alignment):
    Scores clean factual sentences copied verbatim from retrieved 10-K excerpts (guaranteed
    supported, zero human labeling cost). If the target anchor 95th percentile exceeds the
    source 5%-FPR threshold, shifts upward to preserve low false-positive rates on dense
    financial prose.
"""
from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


BUILTIN_PRESETS: dict[str, dict[str, Any]] = {
    "qwen35": {
        "checkpoint": "checkpoints/expanded_sel/rt-qwen35_i101.pt",
        "prior_shift": 1.724147,
        "default_profile": "balanced_fpr05",
        "thresholds": {
            "conservative_fpr02": 1.325402,
            "balanced_fpr05": 0.279614,
            "strict_fpr10": -0.314707,
        },
        "source_stats": {
            "n_train_pos": 2172,
            "n_train_neg": 12180,
            "prior_shift": 1.7241468602100618,
            "n_val_qa_neg": 347,
            "val_neg_mean": -2.7990051916550835,
            "val_neg_median": -2.8234214782714844,
            "source_thresholds": {
                "conservative_fpr02": 1.3254020977020247,
                "balanced_fpr05": 0.27961396574974007,
                "strict_fpr10": -0.31470675468444764,
            },
            "n_val_qa_pos": 22,
            "val_pos_mean": -0.5431949089873921,
            "source_tpr_at_fpr": {
                "conservative_fpr02": 0.045454545454545456,
                "balanced_fpr05": 0.36363636363636365,
                "strict_fpr10": 0.5454545454545454,
            },
        },
    }
}


def sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def calibrated_prob(logit: float, prior_shift: float) -> float:
    """Apply parameter-free class-weight log-odds shift to recover calibrated probability."""
    return sigmoid(float(logit) - float(prior_shift))


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("Cannot compute quantile of empty sequence")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, float(q))) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def compute_source_calibration(
    train_labels: Sequence[int],
    val_neg_logits: Sequence[float],
    val_pos_logits: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute parameter-free prior shift and source-domain fixed-FPR QA thresholds."""
    n_pos = sum(1 for y in train_labels if int(y) == 1)
    n_neg = sum(1 for y in train_labels if int(y) == 0)
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"Training labels must contain both classes, got n_pos={n_pos}, n_neg={n_neg}")
    if not val_neg_logits:
        raise ValueError("val_neg_logits must not be empty")

    prior_shift = math.log(float(n_neg) / float(n_pos))
    neg_sorted = sorted(float(x) for x in val_neg_logits)
    thresholds = {
        "conservative_fpr02": _quantile(neg_sorted, 0.98),
        "balanced_fpr05": _quantile(neg_sorted, 0.95),
        "strict_fpr10": _quantile(neg_sorted, 0.90),
    }
    out: dict[str, Any] = {
        "n_train_pos": n_pos,
        "n_train_neg": n_neg,
        "prior_shift": prior_shift,
        "n_val_qa_neg": len(neg_sorted),
        "val_neg_mean": float(sum(neg_sorted) / len(neg_sorted)),
        "val_neg_median": _quantile(neg_sorted, 0.50),
        "source_thresholds": thresholds,
    }
    if val_pos_logits:
        pos_sorted = sorted(float(x) for x in val_pos_logits)
        out["n_val_qa_pos"] = len(pos_sorted)
        out["val_pos_mean"] = float(sum(pos_sorted) / len(pos_sorted))
        out["source_tpr_at_fpr"] = {
            k: float(sum(1 for v in pos_sorted if v >= thr) / len(pos_sorted))
            for k, thr in thresholds.items()
        }
    return out


def align_with_clean_anchors(
    source_cal: dict[str, Any],
    anchor_logits: Sequence[float],
) -> dict[str, Any]:
    """Align thresholds upward when target-domain clean 10-K anchor sentences shift upward."""
    if not anchor_logits:
        raise ValueError("anchor_logits must not be empty")
    anc_sorted = sorted(float(x) for x in anchor_logits)
    src_thrs = source_cal["source_thresholds"]
    anc_q = {
        "conservative_fpr02": _quantile(anc_sorted, 0.98),
        "balanced_fpr05": _quantile(anc_sorted, 0.95),
        "strict_fpr10": _quantile(anc_sorted, 0.90),
    }
    shift_med = _quantile(anc_sorted, 0.50) - float(source_cal["val_neg_median"])
    aligned_thrs: dict[str, float] = {}
    used_alignment: dict[str, bool] = {}
    for key in ("conservative_fpr02", "balanced_fpr05", "strict_fpr10"):
        src_val = float(src_thrs[key])
        anc_val = float(anc_q[key])
        if anc_val > src_val:
            aligned_thrs[key] = anc_val
            used_alignment[key] = True
        else:
            aligned_thrs[key] = src_val
            used_alignment[key] = False

    fpr_before = {
        k: float(sum(1 for v in anc_sorted if v >= float(src_thrs[k])) / len(anc_sorted))
        for k in ("conservative_fpr02", "balanced_fpr05", "strict_fpr10")
    }
    fpr_after = {
        k: float(sum(1 for v in anc_sorted if v >= float(aligned_thrs[k])) / len(anc_sorted))
        for k in ("conservative_fpr02", "balanced_fpr05", "strict_fpr10")
    }
    return {
        "n_anchors": len(anc_sorted),
        "anchor_mean": float(sum(anc_sorted) / len(anc_sorted)),
        "anchor_median": _quantile(anc_sorted, 0.50),
        "median_domain_shift": shift_med,
        "anchor_quantiles": anc_q,
        "aligned_thresholds": aligned_thrs,
        "shifted_upward": used_alignment,
        "anchor_fpr_before_alignment": fpr_before,
        "anchor_fpr_after_alignment": fpr_after,
    }


@dataclass
class CalibrationResult:
    backbone: str
    checkpoint: str
    prior_shift: float
    default_profile: str
    thresholds: dict[str, float]
    source_stats: dict[str, Any]
    anchor_stats: dict[str, Any] | None = None

    @property
    def default_threshold(self) -> float:
        return float(self.thresholds[self.default_profile])

    def to_dict(self) -> dict[str, Any]:
        return {
            "backbone": self.backbone,
            "checkpoint": self.checkpoint,
            "prior_shift": round(self.prior_shift, 6),
            "default_profile": self.default_profile,
            "default_threshold": round(self.default_threshold, 6),
            "thresholds": {k: round(float(v), 6) for k, v in self.thresholds.items()},
            "source_stats": self.source_stats,
            "anchor_stats": self.anchor_stats,
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationResult":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            backbone=str(data["backbone"]),
            checkpoint=str(data["checkpoint"]),
            prior_shift=float(data["prior_shift"]),
            default_profile=str(data["default_profile"]),
            thresholds={k: float(v) for k, v in data["thresholds"].items()},
            source_stats=dict(data.get("source_stats") or {}),
            anchor_stats=data.get("anchor_stats"),
        )

    @classmethod
    def builtin(cls, backbone: str = "qwen35") -> "CalibrationResult":
        """Return pre-calibrated source RAGTruth presets requiring no external dataset download."""
        if backbone not in BUILTIN_PRESETS:
            raise ValueError(f"No built-in calibration preset for backbone {backbone!r}; pass --calibration JSON")
        p = BUILTIN_PRESETS[backbone]
        return cls(
            backbone=backbone,
            checkpoint=str(p["checkpoint"]),
            prior_shift=float(p["prior_shift"]),
            default_profile=str(p["default_profile"]),
            thresholds={k: float(v) for k, v in p["thresholds"].items()},
            source_stats=json.loads(json.dumps(p["source_stats"])),
            anchor_stats=None,
        )


def extract_clean_prose_anchors(
    chunks: Sequence[dict[str, Any]],
    *,
    n_anchors: int = 100,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample verbatim factual English prose sentences from a user document corpus (zero labels)."""
    rng = random.Random(seed)
    seen: set[str] = set()
    by_group: dict[str, list[dict[str, Any]]] = {}

    for ch in chunks:
        body = str(ch.get("body") or ch.get("text") or "").strip()
        if not body:
            continue
        doc_text = str(ch.get("text") or body)
        group = str(ch.get("company") or ch.get("doc_name") or "default")
        for m in re.finditer(r"([A-Z][^.!?;\n]{45,260}\.)", body):
            sent = " ".join(m.group(1).split())
            words = sent.split()
            if not (10 <= len(words) <= 45):
                continue
            alpha_ratio = sum(1 for c in sent if c.isalpha()) / max(len(sent), 1)
            if alpha_ratio < 0.65:
                continue
            if any(bad in sent.lower() for bad in ("table of contents", "forward-looking statements", "see note", "page ")):
                continue
            key = sent.lower()
            if key in seen:
                continue
            seen.add(key)
            by_group.setdefault(group, []).append(
                {
                    "anchor_id": f"anc_{len(seen):04d}",
                    "company": group,
                    "chunk_id": str(ch.get("chunk_id") or ""),
                    "doc_text": doc_text,
                    "sentence": sent,
                }
            )

    for grp in by_group:
        rng.shuffle(by_group[grp])
    groups = sorted(by_group.keys())
    anchors: list[dict[str, Any]] = []
    idx = 0
    while len(anchors) < n_anchors:
        added = False
        for grp in groups:
            pool = by_group[grp]
            if idx < len(pool):
                anchors.append(pool[idx])
                added = True
                if len(anchors) >= n_anchors:
                    break
        if not added:
            break
        idx += 1
    return anchors


def calibrate_corpus_method_a(
    bundle: Any,
    detector: Any,
    chunks: Sequence[dict[str, Any]],
    *,
    backbone: str = "qwen35",
    checkpoint_label: str | None = None,
    source_cal: dict[str, Any] | None = None,
    n_anchors: int = 100,
    seed: int = 42,
) -> CalibrationResult:
    """Label-free two-step calibration: built-in source presets verified and aligned upward by verbatim corpus anchors."""
    from probetok.data import attach_tokens
    from probetok.train import score_dataset

    base_res = CalibrationResult.builtin(backbone) if source_cal is None else None
    src_stats = dict(source_cal) if source_cal is not None else dict(base_res.source_stats)  # type: ignore[union-attr]
    prior_shift = float(src_stats["prior_shift"])
    ckpt_lbl = checkpoint_label or (base_res.checkpoint if base_res is not None else f"rt-{backbone}")

    anchors = extract_clean_prose_anchors(chunks, n_anchors=n_anchors, seed=seed)
    if not anchors:
        raise ValueError("No suitable clean prose anchor sentences found in the provided corpus chunks")

    samples = []
    for idx, a in enumerate(anchors):
        prompt = (
            "Answer the question strictly using the provided document excerpt.\n\n"
            f"Documents:\nDocument A:\n{a['doc_text']}\n\n"
            "Question: State a verified fact from this document excerpt.\n\nAnswer:"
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
            samples.append(samp)

    preds = score_dataset(bundle, detector, samples, mode="packed", truncate_readout=True)
    anc_logits = [float(r["sents"][0]["logit"]) for r in preds if r["sents"]]
    anchor_cal = align_with_clean_anchors(src_stats, anc_logits)

    return CalibrationResult(
        backbone=backbone,
        checkpoint=ckpt_lbl,
        prior_shift=prior_shift,
        default_profile="balanced_fpr05",
        thresholds=anchor_cal["aligned_thresholds"],
        source_stats=src_stats,
        anchor_stats=anchor_cal,
    )


class ThresholdCalibrator:
    """Thin facade bundling scoring and risk classification for a frozen CalibrationResult."""

    def __init__(self, result: CalibrationResult, *, profile: str | None = None) -> None:
        self.result = result
        self.profile = profile or result.default_profile
        if self.profile not in result.thresholds:
            raise ValueError(f"Unknown threshold profile {self.profile!r}; choices={tuple(result.thresholds)}")

    @property
    def threshold(self) -> float:
        return float(self.result.thresholds[self.profile])

    def classify(self, logit: float) -> dict[str, Any]:
        thr = self.threshold
        prob = calibrated_prob(logit, self.result.prior_shift)
        return {
            "logit": float(logit),
            "calibrated_prob": prob,
            "threshold": thr,
            "profile": self.profile,
            "flagged": bool(float(logit) >= thr),
        }
