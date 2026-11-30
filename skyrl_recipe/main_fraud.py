from __future__ import annotations

import sys
from dataclasses import dataclass, field

import ray
from skyrl.train.config import BaseConfig, EnvironmentConfig, SkyRLGymConfig, SkyRLTrainConfig
from skyrl.train.entrypoints.main_base import BasePPOExp, validate_cfg
from skyrl.train.utils import initialize_ray
from skyrl_gym.envs import register


@dataclass
class FraudReviewEnvConfig(BaseConfig):
    """Typed config passed to ``FraudEnv`` by SkyRL Gym."""

    block_at_or_above: int = 4


@dataclass
class FraudSkyRLGymConfig(SkyRLGymConfig):
    fraud_review: FraudReviewEnvConfig = field(default_factory=FraudReviewEnvConfig)


@dataclass
class FraudEnvironmentConfig(EnvironmentConfig):
    skyrl_gym: FraudSkyRLGymConfig = field(default_factory=FraudSkyRLGymConfig)


@dataclass
class FraudSkyRLTrainConfig(SkyRLTrainConfig):
    environment: FraudEnvironmentConfig = field(default_factory=FraudEnvironmentConfig)


@ray.remote(num_cpus=1)
def skyrl_entrypoint(cfg: FraudSkyRLTrainConfig) -> None:
    # Match SkyRL's official custom-environment pattern: registration must happen
    # inside the Ray entrypoint because the driver registry is not shared with a
    # remote worker process.
    register(
        id="fraud_review",
        entry_point="skyrl_recipe.fraud_env:FraudEnv",
    )
    BasePPOExp(cfg).run()


def main() -> None:
    cfg = FraudSkyRLTrainConfig.from_cli_overrides(sys.argv[1:])
    validate_cfg(cfg)
    initialize_ray(cfg)
    ray.get(skyrl_entrypoint.remote(cfg))


if __name__ == "__main__":
    main()

