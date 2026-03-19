# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
RL²F Trainer: Reinforcement Learning with Language Feedback.

Implements the multi-turn didactic interaction loop from:
"Improving Interactive In-Context Learning from Natural Language Feedback"
https://arxiv.org/abs/2602.16066

When rl2f.max_turns > 1, runs teacher-student interactions: when the student is wrong,
the teacher (conditioned on ground truth) provides feedback. PPO/GRPO trajectories
are collected (all responses with rewards). Uses PPO/GRPO-style update across all
assistant tokens.

When rl2f.max_turns == 1, falls back to standard SPIN (single-turn) behavior.
"""

from contextlib import contextmanager
from pprint import pprint
from codetiming import Timer
import uuid
import torch
from tqdm import tqdm
from recipe.spin.spin_trainer import RaySPINTrainer, compute_response_mask
from verl import DataProto
from verl.trainer.ppo.metric_utils import compute_throughout_metrics, compute_timing_metrics
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.utils.metric import reduce_metrics
import numpy as np



@contextmanager
def _timer(name: str, timing_raw: dict[str, float]):
    with Timer(name=name, logger=None) as timer:
        yield
    timing_raw[name] = timer.last
    
    
class RayRL2FTrainer(RaySPINTrainer):
    """RL²F trainer extending SPIN with optional multi-turn didactic interactions."""

    def fit_rl2f(self):
        """Run RL²F training. Uses multi-turn loop when max_turns > 1, else SPIN's fit_dpo."""
        try:
            max_turns = self.config.rl2f.max_turns
        except (AttributeError, KeyError):
            max_turns = 1
        if max_turns <= 1:
            # Single-turn: use standard SPIN/DPO flow
            return self.fit_dpo()
        # Multi-turn: use didactic interaction loop (delegates to fit_dpo with custom generation)
        return self._fit_rl2f_multiturn()

    def _fit_rl2f_multiturn(self):
        """Multi-turn RL²F: teacher-student didactic loop with PPO/GRPO updates.

        1. Per-sample multi-turn loop: problem -> student gen -> verify -> teacher feedback -> repeat
        2. Collect PPO trajectories (all responses with rewards: 1=correct, 0=wrong)
        3. Compute GRPO advantages, apply PPO update across all assistant tokens
        4. Integration with actor_rollout_wg.generate_sequences for student
        """
        import traceback  # Ensure traceback is imported

        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        # Initialize logger
        logger = None
        try:
            logger = Tracking(
                project_name=self.config.trainer.project_name,
                experiment_name=self.config.trainer.experiment_name,
                default_backend=self.config.trainer.logger,
                config=OmegaConf.to_container(self.config, resolve=True, throw_on_missing=False),
            )
        except Exception as e:
            print(f"Warning: Failed to initialize logger: {e}")

        self.global_steps = 0
        # Load checkpoint before doing anything
        loaded_step = self._load_checkpoint()
        self.global_steps = loaded_step + 1 if loaded_step is not None and loaded_step > 0 else 1
        print(
            f"Starting Online DPO training from global step {self.global_steps}. "
            f"Total steps: {self.total_training_steps}"
        )
        print(f"Reference model update frequency: {self.config.trainer.get('ref_update_freq', 'Not Set')}")

        # Check if reference policy is configured correctly for this mode
        if not self.use_reference_policy:
            print(
                "WARNING: 'use_reference_policy' is False. Periodic reference model update requires a "
                "reference policy worker. DPO updates might fail or use incorrect logic."
            )
            # Consider raising an error if strict adherence is required:
            # raise ValueError("Periodic reference model update requires 'use_reference_policy' to be True "
            #                  "and a configured reference worker.")

        # Perform validation before training
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            print("Running validation before Online DPO training...")
            val_metrics = self._validate()
            pprint(f"Initial validation metrics: {val_metrics}")
            if logger and val_metrics:
                logger.log(data=val_metrics, step=max(0, self.global_steps - 1))
            if self.config.trainer.get("val_only", False):
                print("Validation only mode enabled. Exiting training.")
                if logger and hasattr(logger, "finish"):
                    logger.finish()
                return

        # Add tqdm progress bar
        progress_bar = tqdm(
            total=self.total_training_steps,
            initial=self.global_steps,
            desc="Online DPO Training Progress",
            position=0,
            leave=True,
        )

        last_val_metrics = None
        should_stop = False

        for epoch in range(self.config.trainer.total_epochs):
            if should_stop:
                break
            print(f"--- Starting Online DPO Epoch {epoch} ---")
            try:
                train_iterator = iter(self.train_dataloader)
            except TypeError:
                print("Warning: Dataloader is not iterable.")
                train_iterator = self.train_dataloader  # Fallback attempt

            for batch_idx, batch_dict in enumerate(train_iterator):
                if self.global_steps > self.total_training_steps:
                    should_stop = True
                    break

                metrics = {}
                timing_raw = {}
                step_timer = Timer(logger=None)
                ref_log_prob_computed = False  # Flag to track if ref log probs were computed

                try:  # Outer try-except for the whole step
                    step_timer.start()
                    with _timer("step", timing_raw):
                        batch: DataProto = DataProto.from_single_dict(batch_dict)
                        current_batch_size = batch.batch.batch_size[0]
                        print(
                            f"\n[Step {self.global_steps}, Batch {batch_idx}] Processing batch size: "
                            f"{current_batch_size}"
                        )

                        # --- Reference Model Update ---
                        ref_update_freq = self.config.trainer.get("ref_update_freq", -1)
                        if (
                            self.use_reference_policy
                            and ref_update_freq > 0
                            and self.global_steps % ref_update_freq == 0
                        ):
                            print(f"\n[Step {self.global_steps}] Updating Reference Model Weights from Actor...")
                            try:
                                # --- This requires careful implementation with FSDP ---
                                # 1. Save actor state dict (potentially to CPU memory or disk)
                                #    This needs to be done collectively across actor worker ranks.
                                #    The checkpoint_manager might be adaptable, or use FSDP APIs directly.
                                #    Example placeholder using a conceptual save/load mechanism:
                                actor_state_path = "/tmp/actor_state_mid"  # Temporary path
                                self.actor_rollout_wg.save_checkpoint(actor_state_path)  # Adapt save logic

                                # 2. Load the state dict onto the reference model worker group
                                #    This also needs collective loading on the ref worker ranks.
                                self.ref_policy_wg.load_checkpoint(actor_state_path, None, True)  # Adapt load logic

                                print(f"[Step {self.global_steps}] Reference Model Weights Updated.")
                                # Optionally remove the temporary state file
                                # os.remove(actor_state_path) # Needs rank-aware removal or shared storage

                            except Exception as sync_e:
                                print(f"ERROR during reference model sync at step {self.global_steps}: {sync_e}")
                                traceback.print_exc()

                        # --- RL²F Multi-turn Loop (PPO/GRPO style) ---
                        from recipe.rl2f.rl2f_loop import run_rl2f_multiturn_loop, rl2f_trajectories_to_ppo_batch
                        from verl.trainer.ppo.ray_trainer import compute_advantage
                        from verl.trainer.ppo.core_algos import AdvantageEstimator

                        max_turns = self.config.rl2f.get("max_turns", 3)
                        student_temp = self.config.rl2f.get("student_temperature", 0.7)
                        teacher_temp = self.config.rl2f.get("teacher_temperature", 0.7)
                        prompt_key = self.config.data.get("prompt_key", "prompt")
                        apply_chat_kwargs = (
                            getattr(self.train_dataset, "apply_chat_template_kwargs", {})
                            if self.train_dataset
                            else {}
                        )

                        teacher_model = self.config.rl2f.get("teacher_model", None)

                        with _timer("gen", timing_raw):
                            try:
                                trajectories, rl2f_metrics, gen_batch_for_metrics = run_rl2f_multiturn_loop(
                                    batch=batch,
                                    max_turns=max_turns,
                                    max_prompt_length=self.config.data.max_prompt_length,
                                    max_response_length=OmegaConf.select(
                                        self.config.data, "max_response_length", default=512
                                    ),
                                    tokenizer=self.tokenizer,
                                    processor=self.processor,
                                    apply_chat_template_kwargs=apply_chat_kwargs,
                                    prompt_key=prompt_key,
                                    reward_fn=self.reward_fn,
                                    actor_rollout_wg=self.actor_rollout_wg,
                                    student_temperature=student_temp,
                                    teacher_temperature=teacher_temp,
                                    teacher_model=teacher_model,
                                )
                                gen_batch_for_metrics.meta_info["global_token_num"] = torch.sum(gen_batch_for_metrics.batch["attention_mask"], dim=-1).tolist()
                                metrics.update(rl2f_metrics)
                            except Exception as gen_e:
                                print(f"\n!!!!!!!! ERROR DURING RL²F GENERATION (Step {self.global_steps}) !!!!!!!!")
                                print(gen_e)
                                traceback.print_exc()
                                step_timer.stop()
                                continue

                        with _timer("prepare_ppo_batch", timing_raw):
                            ppo_batch_proto = rl2f_trajectories_to_ppo_batch(
                                trajectories=trajectories,
                                max_prompt_length=self.config.data.max_prompt_length,
                                max_response_length=OmegaConf.select(
                                    self.config.data, "max_response_length", default=512
                                ),
                                pad_token_id=self.tokenizer.pad_token_id,
                            )

                        # --- PPO/GRPO Actor Update ---
                        actor_output = None
                        if self.config.trainer.critic_warmup <= self.global_steps and ppo_batch_proto:
                            # Compute old_log_probs with current actor (online: rollout = training policy)
                            with _timer("policy_log_prob", timing_raw):
                                log_prob_out = self.actor_rollout_wg.compute_log_prob(ppo_batch_proto)
                                ppo_batch_proto = ppo_batch_proto.union(log_prob_out)

                            ppo_batch_proto.meta_info["global_token_num"] = torch.sum(
                                ppo_batch_proto.batch["attention_mask"], dim=-1
                            ).tolist()
                            ppo_batch_proto.batch["token_level_rewards"] = ppo_batch_proto.batch["token_level_scores"]

                            with _timer("compute_advantage", timing_raw):
                                adv_estimator = OmegaConf.select(
                                    self.config, "algorithm.adv_estimator", default="grpo"
                                )
                                if adv_estimator is None:
                                    adv_estimator = AdvantageEstimator.GRPO
                                elif isinstance(adv_estimator, str):
                                    adv_estimator = AdvantageEstimator(adv_estimator)
                                ppo_batch_proto = compute_advantage(
                                    ppo_batch_proto,
                                    adv_estimator=adv_estimator,
                                    gamma=OmegaConf.select(self.config.algorithm, "gamma", 1.0),
                                    lam=OmegaConf.select(self.config.algorithm, "lam", 1.0),
                                    num_repeat=1,
                                    norm_adv_by_std_in_grpo=OmegaConf.select(
                                        self.config.algorithm, "norm_adv_by_std_in_grpo", True
                                    ),
                                    config=OmegaConf.create(dict(getattr(self.config, "algorithm", {}) or {})),
                                )

                            with _timer("update_actor", timing_raw):
                                ppo_batch_proto.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.get(
                                    "multi_turn", {}
                                ).get("enable", False)
                                ppo_batch_proto.meta_info["temperature"] = self.config.rl2f.get(
                                    "student_temperature", 0.7
                                )
                                actor_output = self.actor_rollout_wg.update_actor(ppo_batch_proto)
                            if actor_output and "metrics" in actor_output.meta_info:
                                metrics.update(reduce_metrics(actor_output.meta_info["metrics"]))
                        elif ppo_batch_proto is None:
                            print(
                                f"Skipping actor update at step {self.global_steps} due to no trajectories."
                            )

                        # --- Validation and Saving ---
                        test_freq = OmegaConf.select(self.config.trainer, "test_freq", default=-1)
                        is_last_step = self.global_steps >= self.total_training_steps
                        if (
                            self.val_reward_fn is not None
                            and test_freq > 0
                            and (is_last_step or self.global_steps % test_freq == 0)
                        ):
                            print(f"\nRunning DPO validation at step {self.global_steps}...")
                            val_timing_raw = {}
                            with _timer("testing", val_timing_raw):
                                val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                            if val_metrics:
                                metrics["time/validation_run"] = val_timing_raw.get("testing", 0)
                                metrics.update(val_metrics)
                            else:
                                print("Validation skipped or returned no metrics.")

                        save_freq = OmegaConf.select(self.config.trainer, "save_freq", default=-1)
                        if save_freq > 0 and (is_last_step or self.global_steps % save_freq == 0):
                            print(f"\nSaving DPO checkpoint at step {self.global_steps}...")
                            with _timer("save_checkpoint", timing_raw):
                                self._save_checkpoint()  # Saves actor (and potentially critic if used elsewhere)
                            metrics["time/save_checkpoint"] = timing_raw.get("save_checkpoint", 0)

                    # --- End main step timer context ---

                    # --- Metrics calculation AFTER the 'step' timer block ---
                    # RL²F uses rl2f_metrics from the loop; skip compute_dpo_data_metrics
                    metrics.update(compute_timing_metrics(batch=gen_batch_for_metrics, timing_raw=timing_raw))
                    n_gpus = self.resource_pool_manager.get_n_gpus()
                    if "step" in timing_raw:
                        metrics.update(compute_throughout_metrics(batch=gen_batch_for_metrics, timing_raw=timing_raw, n_gpus=n_gpus))
                    else:
                        print(
                            f"Warning: 'step' key missing from timing_raw at step {self.global_steps}. "
                            f"Skipping throughput."
                        )

                    step_timer.stop()
                    metrics["time/step"] = step_timer.last

                    # Log metrics
                    log_freq = OmegaConf.select(self.config.trainer, "log_freq", default=1)
                    if logger and self.global_steps % log_freq == 0:
                        log_payload = metrics.copy()
                        # Add learning rate to log payload
                        if actor_output and "actor/lr" in metrics:
                            log_payload["actor/lr"] = metrics["actor/lr"]

                        print(f"[Step {self.global_steps} DPO] Logging Step Payload Keys: {list(log_payload.keys())}")
                        try:
                            logger.log(data=log_payload, step=self.global_steps)
                        except Exception as e:
                            print(f"Logging failed at step {self.global_steps}: {e}")

                    # Update progress bar
                    postfix_metrics = {
                        k: f"{v:.3f}" if isinstance(v, float) else v
                        for k, v in metrics.items()
                        if isinstance(v, int | float)
                    }
                    progress_bar.set_postfix(postfix_metrics)

                except Exception as step_e:
                    print(f"\n!!!!!!!! ERROR DURING DPO Step {self.global_steps} !!!!!!!!")
                    print(f"Caught Exception: {step_e}")
                    traceback.print_exc()
                    print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
                    step_timer.stop()
                    should_stop = True
                    break

                if is_last_step or should_stop:
                    print(f"Stopping DPO training at step {self.global_steps}.")
                    break

                self.global_steps += 1
                progress_bar.update(1)

            # End of epoch handling
            if hasattr(self.train_dataloader, "reset"):
                try:
                    self.train_dataloader.reset()
                except Exception as e:
                    print(f"Warning: Failed to reset train dataloader state: {e}")
            if should_stop:
                break

        # --- Final cleanup and logging ---
        progress_bar.close()
        final_step = max(0, self.global_steps - 1)
        print(f"Online DPO Training finished at step {final_step}.")
        # Save final checkpoint
        save_freq = OmegaConf.select(self.config.trainer, "save_freq", default=-1)
        if not self.config.trainer.get("val_only", False) and (save_freq <= 0 or final_step % save_freq != 0):
            print(f"Saving final DPO checkpoint at step {final_step}...")
            self._save_checkpoint()

        # Final validation run
        if self.val_reward_fn and last_val_metrics is None and not self.config.trainer.get("val_only", False):
            print("Running final validation...")
            last_val_metrics = self._validate()
            if last_val_metrics and logger:
                last_val_metrics["final_validation"] = True
                try:
                    logger.log(data=last_val_metrics, step=final_step)
                except Exception as e:
                    print(f"[Final Val Metrics Log Error]: {e}")

        pprint(f"Final validation metrics: {last_val_metrics}")
        if logger and hasattr(logger, "finish"):
            logger.finish()
        print("Online DPO Training Run Complete.")
