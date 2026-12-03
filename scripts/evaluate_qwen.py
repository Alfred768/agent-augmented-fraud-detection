from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoModelForMultimodalLM, AutoProcessor


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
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
) -> None:
    if len(saved) > len(records):
        raise ValueError("Saved inference has more rows than the selected prompt cohort")
    for index, row in enumerate(saved):
        expected = records[index]
        if (
            str(row.get("transaction_id")) != str(expected["transaction_id"])
            or row.get("model") != model
            or row.get("revision") != revision
            or row.get("prompt_sha256") != prompt_sha256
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
    args = parser.parse_args()

    if args.checkpoint_every < 1:
        raise ValueError("--checkpoint-every must be positive")

    records = [row for row in read_jsonl(args.prompts) if row["split"] == args.split]
    if args.limit:
        records = records[: args.limit]
    prompt_sha256 = file_sha256(args.prompts)
    checkpoint = args.output.with_suffix(".partial.jsonl")
    if args.output.exists():
        existing = pd.read_parquet(args.output).to_dict("records")
        validate_saved_rows(
            existing,
            records,
            model=args.model,
            revision=args.revision,
            prompt_sha256=prompt_sha256,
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
    )
    print(
        f"Inference {args.output.stem}: {len(outputs):,}/{len(records):,} rows already saved",
        flush=True,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("This evaluator is intended for a Colab GPU runtime")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    load_options = {
        "revision": args.revision,
        "dtype": dtype,
        "device_map": "auto",
    }
    try:
        model = AutoModelForMultimodalLM.from_pretrained(args.model, **load_options).eval()
    except (KeyError, TypeError, ValueError):
        # A SkyRL language-model-only export may intentionally omit the vision wrapper.
        model = AutoModelForCausalLM.from_pretrained(args.model, **load_options).eval()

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
            if inputs["input_ids"].shape[1] > args.max_prompt_length:
                raise ValueError(
                    f"Prompt {row['transaction_id']} has {inputs['input_ids'].shape[1]} tokens; "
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
                "transaction_id": row["transaction_id"],
                "amount": float(row["amount"]),
                "event_time": row["event_time"],
                "upstream_score": float(row["upstream_score"]),
                "prompt_version": row["prompt_version"],
                "prompt_components": json.dumps(row.get("prompt_components", {}), sort_keys=True),
                "history_events": int(row["history_events"]),
                "prompt_tokens": prompt_tokens,
                "response": response,
                "latency_s": latency,
                "model": args.model,
                "revision": args.revision,
                "prompt_sha256": prompt_sha256,
            }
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
