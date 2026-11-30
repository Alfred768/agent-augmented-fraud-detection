from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def read_jsonl(path: Path) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return pd.DataFrame(records)


def balance_binary(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    counts = frame["ground_truth"].value_counts()
    if set(counts.index) != {0, 1}:
        raise ValueError("Both fraud and legitimate examples are required")
    size = int(counts.min())
    parts = [group.sample(n=size, random_state=seed) for _, group in frame.groupby("ground_truth")]
    return pd.concat(parts, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)


def to_skyrl(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "data_source": "fraud_review",
            "prompt": frame["messages"],
            "env_class": "fraud_review",
            "reward_spec": frame["ground_truth"].map(
                lambda label: {"method": "rule", "ground_truth": str(int(label))}
            ),
            "extra_info": frame.apply(
                lambda row: {
                    "transaction_id": row["transaction_id"],
                    "amount": float(row["amount"]),
                    "event_time": row["event_time"],
                    "split": row["split"],
                },
                axis=1,
            ),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-rows", type=int, default=0)
    args = parser.parse_args()

    prompts = read_jsonl(args.prompts)
    train = prompts.loc[prompts["split"].eq("train_oof")].copy()
    validation = prompts.loc[prompts["split"].eq("validation")].copy()
    train = balance_binary(train, args.seed)
    if args.max_train_rows:
        per_class = min(args.max_train_rows // 2, int(train["ground_truth"].value_counts().min()))
        train = pd.concat(
            [
                group.sample(n=per_class, random_state=args.seed)
                for _, group in train.groupby("ground_truth")
            ],
            ignore_index=True,
        ).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    # Validation remains at natural prevalence. Never balance or resample test.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    to_skyrl(train).to_parquet(args.output_dir / "train.parquet", index=False)
    to_skyrl(validation).to_parquet(args.output_dir / "validation.parquet", index=False)
    summary = {
        "train_rows": len(train),
        "train_fraud_rate": float(train["ground_truth"].mean()),
        "validation_rows": len(validation),
        "validation_fraud_rate": float(validation["ground_truth"].mean()),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

