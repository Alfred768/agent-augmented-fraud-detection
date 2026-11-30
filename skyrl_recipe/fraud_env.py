from __future__ import annotations

import re
from typing import Any

from skyrl_gym.envs.base_text_env import BaseTextEnv, BaseTextEnvStepOutput


class FraudEnv(BaseTextEnv):
    """One-step, deterministic fraud verification environment.

    The model returns ``RISK_LEVEL: N``. Levels 4 and 5 mean block.
    The reward is deliberately outcome-only: +1 for a correct decision, -1 for
    an incorrect decision, and -1.25 for invalid output. Train-set class balance
    is handled by sampling, not by inspecting test labels or transaction amount.
    """

    def __init__(
        self,
        env_config: Any = None,
        extras: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        extras = extras or {}
        reward_spec = extras.get("reward_spec", {})
        self.ground_truth = int(reward_spec["ground_truth"])
        if isinstance(env_config, dict):
            block_at_or_above = env_config.get("block_at_or_above", 4)
        else:
            block_at_or_above = getattr(env_config, "block_at_or_above", 4)
        self.block_at_or_above = int(block_at_or_above)
        self.last_metrics: dict[str, float] = {}

    @staticmethod
    def _parse(action: str) -> int | None:
        match = re.fullmatch(r"RISK_LEVEL:\s*([1-5])", action.strip())
        return int(match.group(1)) if match else None

    def step(self, action: str) -> BaseTextEnvStepOutput:
        self.turns += 1
        level = self._parse(action)
        valid = level is not None
        predicted_fraud = valid and level >= self.block_at_or_above
        correct = valid and int(predicted_fraud) == self.ground_truth
        reward = 1.0 if correct else -1.0
        if not valid:
            reward = -1.25
        self.last_metrics = {
            "valid_format": float(valid),
            "correct": float(correct),
            "predicted_fraud": float(predicted_fraud),
            "fraud_example": float(self.ground_truth),
        }
        return BaseTextEnvStepOutput(
            observations=[],
            reward=reward,
            done=True,
            metadata={
                **self.last_metrics,
            },
            postprocessed_action=action.strip(),
        )

    def get_metrics(self) -> dict[str, Any]:
        return self.last_metrics

