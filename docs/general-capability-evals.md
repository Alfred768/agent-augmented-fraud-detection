# General-capability regression evaluation

Fraud replay is the release benchmark. General LLM benchmarks answer a narrower safety question: did fraud post-training unexpectedly damage instruction following, reasoning, or broad knowledge? They cannot show that a model detects fraud.

## Freeze the harness

Pin one full commit of EleutherAI's `lm-evaluation-harness`, its datasets, task versions, few-shot settings, Qwen chat template, thinking mode, and random seed. Run the identical harness for:

1. pinned base `Qwen/Qwen3.5-9B`;
2. optional 9B SFT ablation;
3. selected merged 9B GRPO checkpoint.

Store raw samples and result JSON in the release report. Do not compare your run with leaderboard numbers that used a different prompt, thinking mode, sampling configuration, or task revision.

## Minimal panel

| Benchmark | Purpose | Role in release |
|---|---|---|
| IFEval | instruction and exact-format following | important guardrail for the one-line contract |
| MMLU-Pro | broad knowledge/reasoning stress test | regression indicator only |
| GSM8K or a current arithmetic set | compact reasoning regression | regression indicator only |
| Fraud parser suite | exact `RISK_LEVEL: N` behavior | fraud-specific hard gate |

Qwen3.5 thinks by default. The payment service uses non-thinking mode, so the primary regression panel must use `enable_thinking=False`. A separate thinking-mode panel is allowed but must not be mixed into the deployment comparison.

## Example workflow

```bash
git clone https://github.com/EleutherAI/lm-evaluation-harness.git external/lm-evaluation-harness
cd external/lm-evaluation-harness
git checkout <FULL_COMMIT_SHA>
python -m pip install -e '.[api]'
lm-eval ls tasks
lm-eval validate --tasks ifeval,leaderboard_mmlu_pro,gsm8k
```

For a local OpenAI-compatible vLLM service, generation-only tasks can use the harness's `local-chat-completions` backend. Confirm the exact model arguments supported by the pinned commit:

```bash
lm-eval run \
  --model local-chat-completions \
  --model_args model=qwen3.5-9b-fraud-rlvr,base_url=http://localhost:8000/v1/chat/completions,num_concurrent=8,max_retries=3,enable_thinking=False \
  --tasks ifeval \
  --apply_chat_template \
  --output_path reports/general-evals/grpo-ifeval
```

Multiple-choice log-likelihood tasks may require the harness's direct `vllm`/`hf` backend rather than a chat-completions API. Use the task/backend compatibility shown by the pinned harness, and keep base and post-trained runs identical.

## Decision rule

Predeclare tolerable regressions, for example no more than 3 percentage points on IFEval and no more than 5 points on secondary tasks. Those numbers are project policy, not Coinbase thresholds. Investigate any larger loss for output collapse, KL drift, tokenizer/template mismatch, over-specialization, or checkpoint-export errors.

General capability is a guardrail. A model that retains MMLU-Pro but misses fraud is not production-ready; a specialized fraud reviewer may accept a modest broad-benchmark loss if fraud, safety, reliability, latency, and scope controls all pass.

