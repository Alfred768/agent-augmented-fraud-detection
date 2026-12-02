from __future__ import annotations

import argparse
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
    args = parser.parse_args()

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
        model = AutoModelForMultimodalLM.from_pretrained(
            args.model, **load_options
        ).eval()
    except (KeyError, TypeError, ValueError):
        # A SkyRL language-model-only export may intentionally omit the vision wrapper.
        model = AutoModelForCausalLM.from_pretrained(
            args.model, **load_options
        ).eval()

    records = [row for row in read_jsonl(args.prompts) if row["split"] == args.split]
    if args.limit:
        records = records[: args.limit]
    outputs: list[dict[str, Any]] = []
    for row in records:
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
                "prompt_components": json.dumps(
                    row.get("prompt_components", {}), sort_keys=True
                ),
                "history_events": int(row["history_events"]),
                "prompt_tokens": prompt_tokens,
                "response": response,
                "latency_s": latency,
                "model": args.model,
                "revision": args.revision,
            }
        if row.get("split") != "test" and "ground_truth" in row:
            output["ground_truth"] = int(row["ground_truth"])
        outputs.append(output)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(outputs).to_parquet(args.output, index=False)
    print(json.dumps({"output": str(args.output), "rows": len(outputs)}, indent=2))


if __name__ == "__main__":
    main()

