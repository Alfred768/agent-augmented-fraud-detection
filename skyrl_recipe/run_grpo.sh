#!/usr/bin/env bash
set -euo pipefail

: "${DATA_DIR:?Set DATA_DIR to the folder containing train.parquet and validation.parquet}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to a persistent checkpoint folder}"

MODEL_ID="${MODEL_ID:-Qwen/Qwen3.5-9B}"
NUM_GPUS="${NUM_GPUS:-1}"
LOGGER="${LOGGER:-console}"
LORA_RANK="${LORA_RANK:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_TARGET_MODULES="${LORA_TARGET_MODULES:-all-linear}"
LEARNING_RATE="${LEARNING_RATE:-1.0e-6}"
EPOCHS="${EPOCHS:-1}"
SEED="${SEED:-2026}"
ENGINE_INIT_KWARGS='{"gdn_prefill_backend": "triton"}'

# This launcher is adapted from SkyRL commit
# a1e34dbf21003f66bd7921487fd47db6c154aba2. The upstream repository has an
# exact Qwen3.5-9B Megatron recipe on 8xH100 and separate Megatron LoRA recipes.
# Coinbase's one-RTX-PRO-6000 configuration is not public, so the single-GPU
# values below are project parameters that require a real 96GB validation run.
#
# Current SkyRL forbids a non-empty generator.chat_template_kwargs together
# with generator.batched=true. We use non-batched generation so
# enable_thinking=false is applied by tokenizer.apply_chat_template.

uv run --isolated --extra megatron --python 3.12 -m skyrl_recipe.main_fraud \
  data.train_data="['${DATA_DIR}/train.parquet']" \
  data.val_data="['${DATA_DIR}/validation.parquet']" \
  trainer.algorithm.advantage_estimator=grpo \
  trainer.policy.model.path="${MODEL_ID}" \
  trainer.strategy=megatron \
  trainer.placement.colocate_all=true \
  trainer.placement.policy_num_nodes=1 \
  trainer.placement.policy_num_gpus_per_node="${NUM_GPUS}" \
  trainer.placement.ref_num_gpus_per_node="${NUM_GPUS}" \
  trainer.policy.megatron_config.tensor_model_parallel_size=1 \
  trainer.policy.megatron_config.pipeline_model_parallel_size=1 \
  trainer.policy.megatron_config.context_parallel_size=1 \
  trainer.policy.megatron_config.expert_model_parallel_size=1 \
  trainer.policy.megatron_config.expert_tensor_parallel_size=null \
  trainer.policy.model.lora.rank="${LORA_RANK}" \
  trainer.policy.model.lora.alpha="${LORA_ALPHA}" \
  trainer.policy.model.lora.target_modules="${LORA_TARGET_MODULES}" \
  trainer.epochs="${EPOCHS}" \
  trainer.update_epochs_per_batch=1 \
  trainer.policy.language_model_only=true \
  trainer.ref.language_model_only=true \
  trainer.train_batch_size=16 \
  trainer.policy_mini_batch_size=8 \
  trainer.micro_train_batch_size_per_gpu=1 \
  trainer.micro_forward_batch_size_per_gpu=1 \
  trainer.policy.optimizer_config.lr="${LEARNING_RATE}" \
  trainer.algorithm.use_kl_loss=true \
  trainer.seed="${SEED}" \
  trainer.max_prompt_length=8192 \
  trainer.eval_batch_size=64 \
  trainer.eval_before_train=true \
  trainer.eval_interval=10 \
  trainer.ckpt_interval=10 \
  trainer.ckpt_path="${OUTPUT_DIR}/checkpoints" \
  trainer.export_path="${OUTPUT_DIR}/exports" \
  trainer.project_name=fraud-review \
  trainer.run_name=qwen-grpo \
  generator.n_samples_per_prompt=8 \
  generator.chat_template_kwargs.enable_thinking=false \
  generator.sampling_params.temperature=1.0 \
  generator.sampling_params.top_p=1.0 \
  generator.sampling_params.max_generate_length=32 \
  generator.eval_sampling_params.temperature=0 \
  generator.eval_sampling_params.max_generate_length=32 \
  generator.inference_engine.backend=vllm \
  generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.language_model_only=true \
  generator.inference_engine.num_engines="${NUM_GPUS}" \
  generator.inference_engine.tensor_parallel_size=1 \
  generator.inference_engine.distributed_executor_backend=mp \
  generator.inference_engine.engine_init_kwargs="${ENGINE_INIT_KWARGS}" \
  generator.inference_engine.weight_sync_backend=nccl \
  generator.inference_engine.gpu_memory_utilization=0.60 \
  generator.batched=false \
  environment.env_class=fraud_review \
  environment.skyrl_gym.fraud_review.block_at_or_above=4 \
  trainer.logger="${LOGGER}" \
  trainer.resume_mode=latest \
  trainer.max_ckpts_to_keep=3 \
  "$@"

