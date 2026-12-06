from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from fraud_detection.serving.prompt import FraudPromptBuilder, PromptComponents


@dataclass(frozen=True)
class PromptVariant:
    name: str
    version: str
    builder: FraudPromptBuilder
    guidance_path: Path
    calibration_path: Path

    def manifest(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "components": self.builder.components.as_dict(),
            "target_input_tokens": self.builder.target_input_tokens,
            "guidance_path": str(self.guidance_path),
            "guidance_sha256": _sha256(self.guidance_path),
            "calibration_path": str(self.calibration_path),
            "calibration_sha256": _sha256(self.calibration_path),
        }


def load_prompt_variants(
    registry_path: str | Path,
    *,
    project_root: str | Path,
) -> list[PromptVariant]:
    """Load a versioned prompt experiment registry in declared order."""
    path = Path(registry_path)
    registry = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw_variants = registry.get("variants")
    if not isinstance(raw_variants, dict) or not raw_variants:
        raise ValueError("Prompt variant registry must define a non-empty `variants` mapping")

    root = Path(project_root)
    variants: list[PromptVariant] = []
    versions: set[str] = set()
    for name, values in raw_variants.items():
        version = str(values["version"])
        if version in versions:
            raise ValueError(f"Duplicate prompt version: {version}")
        versions.add(version)
        guidance_path = _resolve(root, values["guidance_path"])
        calibration_path = _resolve(root, values["calibration_path"])
        component_values = values.get("components", {})
        components = PromptComponents(
            include_history=bool(component_values.get("include_history", True)),
            include_historical_summary=bool(
                component_values.get("include_historical_summary", True)
            ),
            include_guidance=bool(component_values.get("include_guidance", True)),
            include_calibration_examples=bool(
                component_values.get("include_calibration_examples", True)
            ),
            include_upstream_context=bool(
                component_values.get("include_upstream_context", False)
            ),
        )
        variants.append(
            PromptVariant(
                name=str(name),
                version=version,
                guidance_path=guidance_path,
                calibration_path=calibration_path,
                builder=FraudPromptBuilder(
                    guidance_path,
                    calibration_path,
                    prompt_version=version,
                    target_input_tokens=int(values.get("target_input_tokens", 7000)),
                    components=components,
                ),
            )
        )
    return variants


def cohort_sha256(transaction_ids: list[str]) -> str:
    serialized = json.dumps(sorted(transaction_ids), separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
