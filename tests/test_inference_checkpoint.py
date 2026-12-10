from __future__ import annotations

import json

import pytest

from fraud_detection.evaluation.inference_checkpoint import (
    read_inference_checkpoint,
    validate_inference_checkpoint,
)


def _saved_row(identifier: str, *, batch_size: int = 16) -> dict[str, object]:
    return {
        "application_id": identifier,
        "model": "model",
        "revision": "revision",
        "prompt_sha256": "prompt",
        "adapter": None,
        "adapter_sha256": None,
        "inference_batch_size": batch_size,
    }


def test_checkpoint_reader_truncates_interrupted_final_line(tmp_path) -> None:
    checkpoint = tmp_path / "validation.partial.jsonl"
    complete = [_saved_row("1"), _saved_row("2")]
    checkpoint.write_bytes(
        b"".join(json.dumps(row).encode() + b"\n" for row in complete)
        + b'{"application_id":"unfinished"'
    )

    assert read_inference_checkpoint(checkpoint) == complete
    assert checkpoint.read_bytes().endswith(b"\n")


def test_checkpoint_contract_accepts_exact_resume_and_rejects_batch_change() -> None:
    saved = [_saved_row("1")]
    records = [{"application_id": "1"}, {"application_id": "2"}]
    validate_inference_checkpoint(
        saved,
        records,
        model="model",
        revision="revision",
        prompt_sha256="prompt",
        id_field="application_id",
        adapter=None,
        adapter_sha256=None,
        inference_batch_size=16,
    )

    with pytest.raises(ValueError, match="prompt/batch"):
        validate_inference_checkpoint(
            saved,
            records,
            model="model",
            revision="revision",
            prompt_sha256="prompt",
            id_field="application_id",
            adapter=None,
            adapter_sha256=None,
            inference_batch_size=8,
        )
