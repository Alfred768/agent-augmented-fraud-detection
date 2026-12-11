from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig

from fraud_detection.baf.diagnostics import build_prompt_perturbations, extract_cited_fields
from fraud_detection.baf.prompt import BAF_PROMPT_GROUPS
from fraud_detection.evaluation.llm import parse_risk_level

RISK_CANDIDATES = tuple(f"RISK_LEVEL: {level}" for level in range(1, 6))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("rb+") as handle:
        data = handle.read()
        last_complete = data.rfind(b"\n") + 1
        if last_complete < len(data):
            handle.truncate(last_complete)
    return [json.loads(line) for line in data[:last_complete].splitlines() if line.strip()]


def parse_json_object(text: str) -> dict[str, Any] | None:
    value = text.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*", "", value)
        value = re.sub(r"\s*```$", "", value)
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def prompt_token_count(processor: Any, messages: list[dict[str, str]]) -> int:
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    )
    return int(inputs["attention_mask"].sum())


def audit_prompt_lengths(
    processor: Any,
    records: list[dict[str, Any]],
    *,
    max_input_tokens: int,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for record in records:
        for prompt_kind in ("decision_messages", "explanation_messages"):
            rows.append(
                {
                    "application_id": str(record["application_id"]),
                    "prompt_kind": prompt_kind,
                    "tokens": prompt_token_count(processor, record[prompt_kind]),
                }
            )
    frame = pd.DataFrame(rows)
    longest = frame.nlargest(5, "tokens")
    summary = {
        "prompts": len(frame),
        "min_tokens": int(frame["tokens"].min()),
        "p50_tokens": int(frame["tokens"].quantile(0.50)),
        "p95_tokens": int(frame["tokens"].quantile(0.95)),
        "max_tokens": int(frame["tokens"].max()),
        "max_input_tokens": int(max_input_tokens),
    }
    if summary["max_tokens"] > max_input_tokens:
        examples = longest.to_dict("records")
        raise ValueError(
            "Diagnostic prompt token audit failed before model loading: "
            f"{json.dumps(summary)}; longest={json.dumps(examples)}"
        )
    return summary


def generate_response(
    model: Any,
    processor: Any,
    messages: list[dict[str, str]],
    *,
    max_input_tokens: int,
    max_new_tokens: int,
) -> tuple[str, int, float]:
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    ).to(model.device)
    inputs.pop("mm_token_type_ids", None)
    prompt_tokens = int(inputs["attention_mask"].sum())
    if prompt_tokens > max_input_tokens:
        raise ValueError(f"Diagnostic prompt has {prompt_tokens} tokens; max is {max_input_tokens}")
    input_width = int(inputs["input_ids"].shape[1])
    started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    latency = time.perf_counter() - started
    response = processor.decode(generated[0, input_width:], skip_special_tokens=True).strip()
    return response, prompt_tokens, latency


def risk_candidate_probabilities(
    model: Any,
    processor: Any,
    messages: list[dict[str, str]],
    *,
    max_input_tokens: int,
) -> dict[int, float]:
    tokenizer = getattr(processor, "tokenizer", processor)
    prompt = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    )
    prompt_ids = prompt["input_ids"][0].tolist()
    if len(prompt_ids) > max_input_tokens:
        raise ValueError(
            f"Diagnostic scoring prompt has {len(prompt_ids)} tokens; max is {max_input_tokens}"
        )
    candidate_ids = [
        tokenizer(candidate, add_special_tokens=False)["input_ids"]
        for candidate in RISK_CANDIDATES
    ]
    sequences = [prompt_ids + suffix for suffix in candidate_ids]
    padded = tokenizer.pad(
        {"input_ids": sequences},
        padding=True,
        return_tensors="pt",
    ).to(model.device)
    with torch.inference_mode():
        logits = model(**padded).logits
    sequence_width = int(padded["input_ids"].shape[1])
    scores: list[torch.Tensor] = []
    for row_index, suffix in enumerate(candidate_ids):
        pad_width = sequence_width - len(sequences[row_index])
        first_prediction = pad_width + len(prompt_ids) - 1
        token_logits = logits[
            row_index,
            first_prediction : first_prediction + len(suffix),
            :,
        ]
        targets = torch.tensor(suffix, device=token_logits.device)
        log_probs = torch.log_softmax(token_logits.float(), dim=-1)
        scores.append(log_probs.gather(1, targets[:, None]).sum())
    probabilities = torch.softmax(torch.stack(scores), dim=0).cpu().tolist()
    return {level: float(probabilities[level - 1]) for level in range(1, 6)}


def validate_explanation(
    explanation: dict[str, Any] | None, payload: dict[str, Any]
) -> dict[str, Any]:
    if explanation is None:
        return {
            "explanation_valid": False,
            "invalid_cited_fields": None,
            "anonymous_mapping_warning": None,
        }
    allowed: set[str] = set()
    anonymous_values: set[str] = set()
    for group_name, group_fields in BAF_PROMPT_GROUPS:
        group = payload.get(group_name, {})
        for public_name, source_field in group_fields:
            allowed.add(public_name)
            allowed.add(source_field)
            value = group.get(public_name, {}) if isinstance(group, dict) else {}
            if isinstance(value, dict) and value.get("anon"):
                anonymous_values.add(str(value.get("v")))
    cited = extract_cited_fields(explanation)
    invalid = sorted(set(cited) - allowed)
    text = json.dumps(explanation, ensure_ascii=False).lower()
    warning_phrases = (" means ", " stands for ", " corresponds to ")
    anonymous_warning = any(
        code.lower() in text and phrase in text
        for code in anonymous_values
        for phrase in warning_phrases
    )
    risk_level = explanation.get("risk_level")
    return {
        "explanation_valid": isinstance(risk_level, int) and 1 <= risk_level <= 5,
        "invalid_cited_fields": json.dumps(invalid),
        "anonymous_mapping_warning": bool(anonymous_warning),
    }


def validate_checkpoint(
    outputs: list[dict[str, Any]],
    records: list[dict[str, Any]],
    *,
    model: str,
    revision: str,
    prompt_sha256: str,
) -> None:
    if len(outputs) > len(records):
        raise ValueError("Diagnostic checkpoint contains too many rows")
    for index, output in enumerate(outputs):
        if (
            output.get("application_id") != records[index]["application_id"]
            or output.get("model") != model
            or output.get("revision") != revision
            or output.get("prompt_sha256") != prompt_sha256
        ):
            raise ValueError(
                f"Diagnostic checkpoint contract mismatch at row {index + 1}; "
                "use a new output path"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the bounded BAF Qwen diagnostic")
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--perturbations-output", type=Path, required=True)
    parser.add_argument("--max-input-tokens", type=int, default=2048)
    parser.add_argument("--explanation-tokens", type=int, default=256)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--progress-every", type=int, default=5)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--bnb-4bit-use-double-quant", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("This diagnostic requires a Colab GPU runtime")
    records = read_jsonl(args.prompts)
    if len(records) != 100:
        raise ValueError(f"Expected exactly 100 diagnostic records, observed {len(records)}")
    prompt_sha256 = file_sha256(args.prompts)
    checkpoint = args.output.with_suffix(".partial.jsonl")
    outputs = read_jsonl(checkpoint)
    validate_checkpoint(
        outputs,
        records,
        model=args.model,
        revision=args.revision,
        prompt_sha256=prompt_sha256,
    )
    if args.output.exists():
        complete = pd.read_parquet(args.output).to_dict("records")
        validate_checkpoint(
            complete,
            records,
            model=args.model,
            revision=args.revision,
            prompt_sha256=prompt_sha256,
        )
        if len(complete) == len(records) and args.perturbations_output.exists():
            print(f"Already complete: {args.output}", flush=True)
            return
        outputs = complete

    device = torch.cuda.get_device_properties(0)
    capability = torch.cuda.get_device_capability(0)
    dtype = (
        torch.bfloat16
        if capability[0] >= 8 and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    print(
        json.dumps(
            {
                "gpu": device.name,
                "gpu_memory_gib": round(device.total_memory / 1024**3, 2),
                "dtype": str(dtype),
                "saved_rows": len(outputs),
                "total_rows": len(records),
            }
        ),
        flush=True,
    )
    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    tokenizer = getattr(processor, "tokenizer", processor)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    token_audit = audit_prompt_lengths(
        processor,
        records,
        max_input_tokens=args.max_input_tokens,
    )
    print(json.dumps({"prompt_token_audit": token_audit}), flush=True)
    load_options: dict[str, Any] = {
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
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_options).eval()
    torch.cuda.reset_peak_memory_stats()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    initial_saved = len(outputs)
    started = time.perf_counter()
    with checkpoint.open("a", encoding="utf-8") as handle:
        for record in records[len(outputs) :]:
            decision, prompt_tokens, decision_latency = generate_response(
                model,
                processor,
                record["decision_messages"],
                max_input_tokens=args.max_input_tokens,
                max_new_tokens=8,
            )
            probabilities = risk_candidate_probabilities(
                model,
                processor,
                record["decision_messages"],
                max_input_tokens=args.max_input_tokens,
            )
            explanation_text, _, explanation_latency = generate_response(
                model,
                processor,
                record["explanation_messages"],
                max_input_tokens=args.max_input_tokens,
                max_new_tokens=args.explanation_tokens,
            )
            explanation = parse_json_object(explanation_text)
            checks = validate_explanation(explanation, record["payload"])
            output: dict[str, Any] = {
                "application_id": record["application_id"],
                "ground_truth": int(record["ground_truth"]),
                "upstream_score": float(record["upstream_score"]),
                "score_quantile": int(record["score_quantile"]),
                "decision_response": decision,
                "decision_risk_level": parse_risk_level(decision),
                "explanation_response": explanation_text,
                "explanation_json": json.dumps(explanation) if explanation is not None else None,
                "explanation_risk_level": (
                    explanation.get("risk_level") if explanation is not None else None
                ),
                "prompt_tokens": prompt_tokens,
                "decision_latency_s": decision_latency,
                "explanation_latency_s": explanation_latency,
                "relative_expected_risk": sum(
                    level * probability for level, probability in probabilities.items()
                ),
                "model": args.model,
                "revision": args.revision,
                "prompt_sha256": prompt_sha256,
                "profile_sha256": record["profile_sha256"],
                **{f"relative_p_level_{level}": probabilities[level] for level in range(1, 6)},
                **checks,
            }
            outputs.append(output)
            handle.write(json.dumps(output, separators=(",", ":")) + "\n")
            handle.flush()
            if len(outputs) % args.checkpoint_every == 0 or len(outputs) == len(records):
                try:
                    os.fsync(handle.fileno())
                except OSError as exc:
                    print(f"CHECKPOINT fsync warning: {exc}", flush=True)
                print(
                    f"CHECKPOINT saved={len(outputs)}/{len(records)} path={checkpoint}",
                    flush=True,
                )
            if len(outputs) % args.progress_every == 0 or len(outputs) == len(records):
                elapsed = time.perf_counter() - started
                session_rows = len(outputs) - initial_saved
                rate = session_rows / elapsed if elapsed else 0.0
                eta = (len(records) - len(outputs)) / rate if rate else float("inf")
                print(
                    f"diagnostic: {len(outputs)}/{len(records)} ({len(outputs) / len(records):.1%}) "
                    f"rate={rate:.2f} rows/s eta={eta / 60:.1f}m "
                    f"gpu_alloc={torch.cuda.memory_allocated() / 1024**3:.2f}GiB "
                    f"peak={torch.cuda.max_memory_allocated() / 1024**3:.2f}GiB",
                    flush=True,
                )

    frame = pd.DataFrame(outputs)
    temporary = args.output.with_suffix(".writing.parquet")
    frame.to_parquet(temporary, index=False)
    temporary.replace(args.output)
    checkpoint.unlink(missing_ok=True)

    record_by_id = {record["application_id"]: record for record in records}
    hard_legitimate = frame.loc[frame["ground_truth"].eq(0)].nlargest(
        5, "relative_p_level_5"
    )
    hard_fraud = frame.loc[frame["ground_truth"].eq(1)].nsmallest(5, "relative_p_level_5")
    perturbation_rows: list[dict[str, Any]] = []
    for output in pd.concat([hard_legitimate, hard_fraud]).to_dict("records"):
        record = record_by_id[str(output["application_id"])]
        explanation = (
            json.loads(output["explanation_json"]) if output["explanation_json"] else None
        )
        cited_fields = extract_cited_fields(explanation)
        for perturbation in build_prompt_perturbations(record, cited_fields):
            probabilities = risk_candidate_probabilities(
                model,
                processor,
                perturbation["decision_messages"],
                max_input_tokens=args.max_input_tokens,
            )
            perturbation_rows.append(
                {
                    "application_id": record["application_id"],
                    "ground_truth": int(record["ground_truth"]),
                    "perturbation": perturbation["perturbation"],
                    "baseline_p_level_5": float(output["relative_p_level_5"]),
                    "perturbed_p_level_5": probabilities[5],
                    "delta_p_level_5": probabilities[5]
                    - float(output["relative_p_level_5"]),
                    "baseline_expected_risk": float(output["relative_expected_risk"]),
                    "perturbed_expected_risk": sum(
                        level * probability for level, probability in probabilities.items()
                    ),
                    **{
                        f"relative_p_level_{level}": probabilities[level]
                        for level in range(1, 6)
                    },
                }
            )
    args.perturbations_output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(perturbation_rows).to_parquet(args.perturbations_output, index=False)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "rows": len(frame),
                "perturbations_output": str(args.perturbations_output),
                "perturbations": len(perturbation_rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
