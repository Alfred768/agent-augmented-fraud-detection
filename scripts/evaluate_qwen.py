from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForMultimodalLM,
    AutoProcessor,
    BitsAndBytesConfig,
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_sha256(path: Path | None) -> str | None:
    """Hash a file or model-adapter directory without depending on archive metadata."""
    if path is None:
        return None
    if path.is_file():
        return file_sha256(path)
    if not path.is_dir():
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    files = sorted(candidate for candidate in path.rglob("*") if candidate.is_file())
    if not files:
        raise ValueError(f"Adapter directory is empty: {path}")
    for candidate in files:
        digest.update(candidate.relative_to(path).as_posix().encode("utf-8"))
        with candidate.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def validate_saved_rows(
    saved: list[dict[str, Any]],
    records: list[dict[str, Any]],
    *,
    model: str,
    revision: str,
    prompt_sha256: str,
    id_field: str,
    adapter: str | None,
    adapter_sha256: str | None,
) -> None:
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
        ):
            raise ValueError(
                f"Saved inference differs from this model/revision/prompt at row {index + 1}; "
                "use a different output path for a new experiment"
            )


def read_checkpoint(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    # A terminated process may leave an unfinished final JSON line.
    with path.open("rb+") as handle:
        data = handle.read()
        last_complete = data.rfind(b"\n") + 1
        if last_complete < len(data):
            handle.truncate(last_complete)
    return [json.loads(line) for line in data[:last_complete].splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate frozen Qwen fraud-review outputs")
    parser.add_argument("--model", required=True, help="HF model ID or merged local checkpoint")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-prompt-length", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument(
        "--id-field",
        choices=["auto", "transaction_id", "application_id"],
        default="auto",
    )
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--bnb-4bit-use-double-quant", action="store_true")
    parser.add_argument(
        "--adapter",
        type=Path,
        help="Optional local PEFT/LoRA adapter to load on top of --model",
    )
    parser.add_argument(
        "--language-model-only",
        action="store_true",
        help="Try the causal-LM wrapper before the multimodal wrapper",
    )
    args = parser.parse_args()

    if args.checkpoint_every < 1:
        raise ValueError("--checkpoint-every must be positive")

    records = [row for row in read_jsonl(args.prompts) if row["split"] == args.split]
    if args.limit:
        records = records[: args.limit]
    prompt_sha256 = file_sha256(args.prompts)
    adapter = str(args.adapter.resolve()) if args.adapter else None
    adapter_sha256 = artifact_sha256(args.adapter.resolve() if args.adapter else None)
    id_field = args.id_field
    if id_field == "auto":
        candidates = [
            field
            for field in ("transaction_id", "application_id")
            if records and field in records[0]
        ]
        if len(candidates) != 1:
            raise ValueError(
                "Unable to infer a unique prompt identifier; pass --id-field explicitly"
            )
        id_field = candidates[0]
    checkpoint = args.output.with_suffix(".partial.jsonl")
    if args.output.exists():
        existing = pd.read_parquet(args.output).to_dict("records")
        validate_saved_rows(
            existing,
            records,
            model=args.model,
            revision=args.revision,
            prompt_sha256=prompt_sha256,
            id_field=id_field,
            adapter=adapter,
            adapter_sha256=adapter_sha256,
        )
        if len(existing) == len(records):
            print(f"Already complete: {args.output} ({len(records):,} rows)", flush=True)
            return
        raise ValueError(f"Incomplete final output: {args.output}")
    outputs = read_checkpoint(checkpoint)
    validate_saved_rows(
        outputs,
        records,
        model=args.model,
        revision=args.revision,
        prompt_sha256=prompt_sha256,
        id_field=id_field,
        adapter=adapter,
        adapter_sha256=adapter_sha256,
    )
    print(
        f"Inference {args.output.stem}: {len(outputs):,}/{len(records):,} rows already saved",
        flush=True,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("This evaluator is intended for a Colab GPU runtime")
    device = torch.cuda.get_device_properties(0)
    compute_capability = torch.cuda.get_device_capability(0)
    dtype = (
        torch.bfloat16
        if compute_capability[0] >= 8 and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    print(
        json.dumps(
            {
                "gpu": device.name,
                "gpu_memory_gib": round(device.total_memory / 1024**3, 2),
                "compute_capability": ".".join(map(str, compute_capability)),
                "dtype": str(dtype),
                "load_in_4bit": bool(args.load_in_4bit),
                "language_model_only": bool(args.language_model_only),
                "id_field": id_field,
                "adapter": adapter,
                "adapter_sha256": adapter_sha256,
            }
        ),
        flush=True,
    )
    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    load_options = {
        "revision": args.revision,
        "dtype": dtype,
        "device_map": "auto",
    }
    if args.load_in_4bit:
        load_options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=bool(args.bnb_4bit_use_double_quant),
        )
    model_classes = (
        (AutoModelForCausalLM, AutoModelForMultimodalLM)
        if args.language_model_only
        else (AutoModelForMultimodalLM, AutoModelForCausalLM)
    )
    load_errors: list[str] = []
    model = None
    loaded_as_causal_lm = False
    for model_class in model_classes:
        try:
            model = model_class.from_pretrained(args.model, **load_options).eval()
            loaded_as_causal_lm = model_class is AutoModelForCausalLM
            break
        except (KeyError, TypeError, ValueError) as exc:
            load_errors.append(f"{model_class.__name__}: {exc}")
    if model is None:
        raise RuntimeError("Unable to load Qwen model: " + " | ".join(load_errors))
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False).eval()
    print(
        json.dumps({"model_memory_bytes": int(model.get_memory_footprint())}),
        flush=True,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    started_total = time.perf_counter()
    with checkpoint.open("a", encoding="utf-8") as checkpoint_handle:
        for index, row in enumerate(records[len(outputs) :], start=len(outputs) + 1):
            inputs = processor.apply_chat_template(
                row["messages"],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=False,
            ).to(model.device)
            # Qwen3.5's shared processor emits this multimodal-only key even for a
            # text-only prompt. AutoModelForCausalLM correctly rejects it as unused.
            if loaded_as_causal_lm:
                inputs.pop("mm_token_type_ids", None)
            if inputs["input_ids"].shape[1] > args.max_prompt_length:
                raise ValueError(
                    f"Prompt {row[id_field]} has {inputs['input_ids'].shape[1]} tokens; "
                    f"maximum is {args.max_prompt_length}. Rebuild and version the prompt instead "
                    "of silently truncating it."
                )
            prompt_tokens = int(inputs["input_ids"].shape[1])
            started = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                )
            latency = time.perf_counter() - started
            response = processor.decode(
                generated[0, inputs.input_ids.shape[1] :], skip_special_tokens=True
            ).strip()
            output = {
                id_field: row[id_field],
                "upstream_score": float(row["upstream_score"]),
                "prompt_version": row["prompt_version"],
                "prompt_components": json.dumps(row.get("prompt_components", {}), sort_keys=True),
                "history_events": int(row.get("history_events", 0)),
                "prompt_tokens": prompt_tokens,
                "response": response,
                "latency_s": latency,
                "model": args.model,
                "revision": args.revision,
                "prompt_sha256": prompt_sha256,
                "load_in_4bit": bool(args.load_in_4bit),
                "adapter": adapter,
                "adapter_sha256": adapter_sha256,
            }
            for optional_field in (
                "amount",
                "event_time",
                "application_month",
                "template_sha256",
                "schema_sha256",
            ):
                if optional_field in row:
                    output[optional_field] = row[optional_field]
            if row.get("split") != "test" and "ground_truth" in row:
                output["ground_truth"] = int(row["ground_truth"])
            outputs.append(output)
            checkpoint_handle.write(json.dumps(output, separators=(",", ":")) + "\n")
            if index % args.checkpoint_every == 0 or index == len(records):
                checkpoint_handle.flush()
                elapsed = time.perf_counter() - started_total
                print(
                    f"{args.output.stem}: {index:,}/{len(records):,} "
                    f"({index / len(records):.1%}); session elapsed {elapsed / 60:.1f} min",
                    flush=True,
                )

    temporary_output = args.output.with_suffix(".writing.parquet")
    pd.DataFrame(outputs).to_parquet(temporary_output, index=False)
    temporary_output.replace(args.output)
    checkpoint.unlink(missing_ok=True)
    print(json.dumps({"output": str(args.output), "rows": len(outputs)}, indent=2))


if __name__ == "__main__":
    main()
