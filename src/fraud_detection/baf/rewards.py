from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

_EXACT_RISK_LEVEL = re.compile(r"RISK_LEVEL:\s*([1-5])")


def baf_outcome_rewards(
    completions: Sequence[Any],
    ground_truth: Sequence[int | str],
    **_: Any,
) -> list[float]:
    """Return the fixed asymmetric BAF policy reward used by TRL GRPO.

    Exact-format correct decisions receive +1. False negatives receive -1,
    false positives receive -4, and invalid output receives -5. Only level 5
    means reject, matching the frozen downstream policy.
    """
    if len(completions) != len(ground_truth):
        raise ValueError("completions and ground_truth must be aligned")
    rewards: list[float] = []
    for completion, raw_label in zip(completions, ground_truth, strict=True):
        label = int(raw_label)
        if label not in {0, 1}:
            raise ValueError(f"ground_truth must be binary, observed {raw_label!r}")
        text = _completion_text(completion).strip()
        match = _EXACT_RISK_LEVEL.fullmatch(text)
        if match is None:
            rewards.append(-5.0)
            continue
        predicted_fraud = int(match.group(1)) == 5
        if int(predicted_fraud) == label:
            rewards.append(1.0)
        elif predicted_fraud:
            rewards.append(-4.0)
        else:
            rewards.append(-1.0)
    return rewards


def _completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict) and "content" in last:
            return str(last["content"])
    return str(completion)
