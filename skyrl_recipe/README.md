# SkyRL GRPO recipe

This folder is a version-sensitive handoff for Lab 9. It is adapted against
SkyRL commit `a1e34dbf21003f66bd7921487fd47db6c154aba2` and deliberately stays
separate from the lighter Transformers/TRL Colab runtime. See
`references/upstreams.yaml` for the inspected upstream files and license.

1. Complete notebooks 00–03 and create the frozen `review_prompts.jsonl`. The canonical run does
   not require the optional SFT adapter.
2. Provision the canonical one-GPU training profile: Qwen3.5-9B on an NVIDIA RTX PRO 6000 96GB,
   matching Coinbase's published setup. A Colab notebook may orchestrate the run, but the canonical
   hardware is normally obtained from Anyscale or another GPU cloud. SkyRL currently requires
   Python 3.12 and a CUDA stack compatible with its pinned commit.
3. From this repository, prepare SkyRL records:

   ```bash
   python -m skyrl_recipe.prepare_dataset \
     --prompts /path/to/review_prompts.jsonl \
     --output-dir /path/to/skyrl-data
   ```

4. Clone SkyRL, check out the pinned commit above, install its `megatron` extra, and
   make this repository importable in that environment.
5. Set `DATA_DIR` and `OUTPUT_DIR`, then launch `run_grpo.sh`. It defaults to Qwen3.5-9B,
   Megatron, vLLM, GRPO, and LoRA. The canonical Coinbase-aligned run starts from the unadapted 9B
   checkpoint. SFT→GRPO is a separate educational ablation.

The recipe requests Qwen3.5 non-thinking rendering with
`generator.chat_template_kwargs.enable_thinking=false`. At the pinned commit,
SkyRL rejects this field when batched generation is enabled, so the reference
launcher uses `generator.batched=false`. This is correct but may reduce rollout
throughput. A batched variant requires a verified vLLM chat-template path and a
token-level parity test before it replaces the reference launcher.

The pinned upstream Qwen3.5-9B example uses 8xH100 and does not enable LoRA.
SkyRL provides LoRA recipes for other Qwen sizes. The project launcher combines
those public patterns to target Coinbase's published one-RTX-PRO-6000 profile;
that combination is **not validated** until the 96GB smoke run, restart test,
and full training run have completed.

Coinbase did not publish its LoRA rank, learning rate, batch size, rollout group size, KL setting,
or number of updates. The shell defaults are project parameters, not Coinbase parameters. SkyRL
evolves quickly: compare every override with the configuration dataclasses at the pinned commit.

