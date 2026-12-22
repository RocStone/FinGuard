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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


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
