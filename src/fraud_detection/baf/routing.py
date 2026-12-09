from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


def _logit(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values.astype(float), 1e-7, 1.0 - 1e-7)
    return np.log(clipped / (1.0 - clipped))


@dataclass(frozen=True)
class BafUncertaintyRouter:
    decision_threshold: float
    review_margin_cutoff: float
    target_review_rate: float
    maximum_legitimate_decline_rate: float

    def apply(self, scores: pd.Series | np.ndarray) -> pd.Series:
        index = scores.index if isinstance(scores, pd.Series) else None
        values = np.asarray(scores, dtype=float)
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError("BAF upstream scores must be finite probabilities")
        threshold_logit = _logit(np.asarray([self.decision_threshold]))[0]
        lower_margin = threshold_logit - _logit(values)
        blocked = values >= self.decision_threshold
        reviewed = ~blocked & (lower_margin <= self.review_margin_cutoff)
        actions = np.where(reviewed, "review", np.where(blocked, "block", "allow"))
        return pd.Series(actions, index=index, dtype="string").astype(str)

    def to_dict(self) -> dict[str, float]:
        return {
            "decision_threshold": self.decision_threshold,
            "review_margin_cutoff": self.review_margin_cutoff,
            "target_review_rate": self.target_review_rate,
            "maximum_legitimate_decline_rate": self.maximum_legitimate_decline_rate,
        }


def select_baf_uncertainty_router(
    labels: pd.Series | np.ndarray,
    scores: pd.Series | np.ndarray,
    *,
    target_review_rate: float = 0.10,
    maximum_legitimate_decline_rate: float = 0.01,
) -> BafUncertaintyRouter:
    """Select a count-based block threshold and a one-sided review band.

    The threshold maximizes fraud recall subject to the legitimate-application decline
    constraint. Scores at or above it are terminal blocks. The review band contains the
    target share immediately below that threshold, measured by logit distance. This preserves
    high-confidence blocks while sending lower-confidence boundary cases to the reviewer.
    """
    y = np.asarray(labels, dtype=int)
    p = np.asarray(scores, dtype=float)
    if len(y) != len(p) or not len(y):
        raise ValueError("labels and scores must be aligned and non-empty")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("labels must contain both binary classes")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("scores must be finite probabilities")
    if not 0 < target_review_rate < 1:
        raise ValueError("target_review_rate must be within (0, 1)")
    if not 0 <= maximum_legitimate_decline_rate < 1:
        raise ValueError("maximum_legitimate_decline_rate must be within [0, 1)")

    order = np.argsort(-p, kind="mergesort")
    sorted_scores = p[order]
    sorted_labels = y[order]
    legitimate_total = int((y == 0).sum())
    fraud_total = int((y == 1).sum())
    cumulative_fp = np.cumsum(sorted_labels == 0)
    cumulative_tp = np.cumsum(sorted_labels == 1)
    group_end = np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    candidate_indices = np.flatnonzero(group_end)
    fpr = cumulative_fp[candidate_indices] / legitimate_total
    recall = cumulative_tp[candidate_indices] / fraud_total
    feasible = candidate_indices[fpr <= maximum_legitimate_decline_rate]
    if not len(feasible):
        threshold = float(np.nextafter(sorted_scores.max(), np.inf))
    else:
        feasible_recall = recall[fpr <= maximum_legitimate_decline_rate]
        best_index = feasible[np.argmax(feasible_recall)]
        threshold = float(sorted_scores[best_index])

    below_threshold = p < threshold
    lower_margins = _logit(np.asarray([threshold]))[0] - _logit(p[below_threshold])
    target_review_rows = min(
        int(np.ceil(target_review_rate * len(p))),
        len(lower_margins),
    )
    if target_review_rows < 1:
        raise ValueError("No rows remain below the BAF block threshold for review")
    margin_cutoff = float(
        np.partition(lower_margins, target_review_rows - 1)[target_review_rows - 1]
    )
    return BafUncertaintyRouter(
        decision_threshold=threshold,
        review_margin_cutoff=margin_cutoff,
        target_review_rate=float(target_review_rate),
        maximum_legitimate_decline_rate=float(maximum_legitimate_decline_rate),
    )


def baf_routing_report(
    labels: pd.Series | np.ndarray,
    scores: pd.Series | np.ndarray,
    router: BafUncertaintyRouter,
) -> dict[str, Any]:
    y = np.asarray(labels, dtype=int)
    actions = router.apply(scores)
    fraud = y == 1
    legitimate = ~fraud
    return {
        "route_counts": actions.value_counts().to_dict(),
        "review_rate": float(actions.eq("review").mean()),
        "upstream_block_rate": float(actions.eq("block").mean()),
        "upstream_legitimate_decline_rate": float(actions[legitimate].eq("block").mean()),
        "fraud_review_coverage": float(actions[fraud].eq("review").mean()),
        "fraud_block_recall": float(actions[fraud].eq("block").mean()),
        "fraud_block_or_review_coverage": float(actions[fraud].isin({"block", "review"}).mean()),
        "fraud_allow_rate": float(actions[fraud].eq("allow").mean()),
    }
