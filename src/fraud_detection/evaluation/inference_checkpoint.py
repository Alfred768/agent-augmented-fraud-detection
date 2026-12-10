from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_inference_checkpoint(path: Path) -> list[dict[str, Any]]:
    """Read complete JSONL rows and discard a partial final write after interruption."""
    if not path.exists():
        return []
    with path.open("rb+") as handle:
        data = handle.read()
        last_complete = data.rfind(b"\n") + 1
        if last_complete < len(data):
            handle.truncate(last_complete)
    return [json.loads(line) for line in data[:last_complete].splitlines() if line.strip()]


def validate_inference_checkpoint(
    saved: list[dict[str, Any]],
    records: list[dict[str, Any]],
    *,
    model: str,
    revision: str,
    prompt_sha256: str,
    id_field: str,
    adapter: str | None,
    adapter_sha256: str | None,
    inference_batch_size: int,
) -> None:
    """Reject resume data created by a different frozen inference contract."""
    if len(saved) > len(records):
        raise ValueError("Saved inference has more rows than the selected prompt cohort")
    for index, row in enumerate(saved):
        expected = records[index]
        if (
            str(row.get(id_field)) != str(expected[id_field])
            or row.get("model") != model
            or row.get("revision") != revision
            or row.get("prompt_sha256") != prompt_sha256
            or row.get("adapter") != adapter
            or row.get("adapter_sha256") != adapter_sha256
            or int(row.get("inference_batch_size", 1)) != inference_batch_size
        ):
            raise ValueError(
                f"Saved inference differs from this model/revision/prompt/batch at row "
                f"{index + 1}; use a different output path for a new experiment"
            )
