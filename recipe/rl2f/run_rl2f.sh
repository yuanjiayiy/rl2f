#!/bin/bash
# RL²F: Reinforcement Learning with Language Feedback
# Paper: https://arxiv.org/abs/2602.16066
#
# Multi-turn didactic interactions: teacher provides feedback when student is wrong,
# student tries again until correct or max_turns. Trains models to learn from language feedback.
set -e
set -x

# Base directory for verl_collaborative
VERL_WORKDIR=$HOME

# Scratch directory for large files (checkpoints, rollout data)
# This has much more disk space than $HOME
SCRATCH_DIR=$HOME/scratch


export VISIBLE_DEVICES=0
export HYDRA_FULL_ERROR=1
MODEL_PATH=Qwen/Qwen2.5-0.5B-Instruct

# rl2f.max_turns=1 uses single-turn (SPIN); rl2f.max_turns>1 enables multi-turn teacher-student loop
CUDA_VISIBLE_DEVICES=${VISIBLE_DEVICES} python3 -m recipe.rl2f.main_rl2f \
  data.train_files=$HOME/data/gsm8k/train.parquet \
  data.val_files=$HOME/data/gsm8k/test.parquet \
  data.train_batch_size=64 \
  data.max_prompt_length=1024 \
  data.max_response_length=1024 \
  rl2f.max_turns=5 \
  algorithm.use_kl_in_reward=true \
  actor_rollout_ref.model.path=$MODEL_PATH \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=64 \
  actor_rollout_ref.actor.ppo_micro_batch_size=8 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.log_prob_micro_batch_size=64 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
  actor_rollout_ref.ref.log_prob_micro_batch_size=64 \
  algorithm.kl_ctrl.kl_coef=0.001 \
  reward_model.enable=false \
  reward_model.reward_manager=naive \
  trainer.logger=console \
  trainer.val_before_train=True \
  trainer.n_gpus_per_node=1 \
  trainer.nnodes=1 \
  trainer.save_freq=-1 \
  trainer.test_freq=1 \
  +trainer.log_freq=1 \
  trainer.ref_update_freq=1 \
  trainer.total_epochs=1000 2>&1 | tee rl2f_demo.log
