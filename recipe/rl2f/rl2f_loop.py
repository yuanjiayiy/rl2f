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
RL²F multi-turn didactic loop: problem -> student gen -> verify -> teacher feedback -> repeat.

Collects PPO/GRPO trajectories: all responses (correct and wrong) with rewards.
Uses PPO/GRPO-style update across all assistant tokens.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from tensordict import TensorDict

from recipe.rl2f.teacher import build_student_prompt_with_feedback, build_teacher_prompt
from recipe.rl2f.verify import verify_response
from verl import DataProto
from verl.utils import torch_functional as verl_F
from verl.utils.model import compute_position_id_with_mask


@dataclass
class PPOTrajectory:
    """A single trajectory for PPO/GRPO: (prompt, response, reward)."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    prompts: torch.Tensor
    responses: torch.Tensor
    prompt_len: int
    resp_valid_len: int  # number of valid tokens in response (before padding)
    reward: float
    rollout_log_probs: torch.Tensor | None
    uid: int  # problem index for GRPO grouping


def _messages_to_dataproto(
    messages_list: list[list[dict]],
    tokenizer,
    processor,
    max_prompt_length: int,
    apply_chat_template_kwargs: dict,
    reward_model_meta: list[dict],
    data_sources: list[str],
    images_list: list[list] | None = None,
) -> DataProto:
    """Convert a list of message lists to a batched DataProto for generation.

    Args:
        images_list: Optional list of image lists (one per sample). When provided,
            processor receives images for multimodal prompts.
    """
    input_ids_list = []
    attention_mask_list = []
    raw_prompt_ids_list = []
    multi_modal_data_list = []

    for i, messages in enumerate(messages_list):
        images = (images_list[i] if images_list and i < len(images_list) else None) or []

        if processor is not None:
            raw_prompt = processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False, **apply_chat_template_kwargs
            )
            model_inputs = processor(
                text=[raw_prompt], images=images if images else None, return_tensors="pt"
            )
        else:
            raw_prompt = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False, **apply_chat_template_kwargs
            )
            model_inputs = tokenizer(raw_prompt, return_tensors="pt", add_special_tokens=False)

        input_ids = model_inputs["input_ids"]
        attention_mask = model_inputs["attention_mask"]

        input_ids, attention_mask = verl_F.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=max_prompt_length,
            pad_token_id=tokenizer.pad_token_id,
            left_pad=True,
            truncation="left",
        )
        position_ids = compute_position_id_with_mask(attention_mask)

        input_ids_list.append(input_ids.squeeze(0))
        attention_mask_list.append(attention_mask.squeeze(0))
        raw_prompt_ids = tokenizer.encode(raw_prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > max_prompt_length:
            raw_prompt_ids = raw_prompt_ids[-max_prompt_length:]
        raw_prompt_ids_list.append(raw_prompt_ids)
        if images:
            multi_modal_data_list.append({"image": images})
        else:
            multi_modal_data_list.append({})

    input_ids = torch.stack(input_ids_list, dim=0)
    attention_mask = torch.stack(attention_mask_list, dim=0)
    position_ids = compute_position_id_with_mask(attention_mask)

    batch = TensorDict(
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        },
        batch_size=(len(messages_list),),
    )
    non_tensor_batch = {
        "raw_prompt_ids": np.array(raw_prompt_ids_list, dtype=object),
        "reward_model": np.array(reward_model_meta, dtype=object),
        "data_source": np.array(data_sources, dtype=object),
    }
    if multi_modal_data_list and any(m for m in multi_modal_data_list):
        non_tensor_batch["multi_modal_data"] = np.array(multi_modal_data_list, dtype=object)
    return DataProto(batch=batch, non_tensor_batch=non_tensor_batch)


def _extract_problem(batch: DataProto, idx: int, prompt_key: str, tokenizer) -> str:
    """Extract problem text from batch for sample idx."""
    if "full_prompts" in batch.non_tensor_batch:
        fp = batch.non_tensor_batch["full_prompts"]
        if isinstance(fp, np.ndarray):
            return str(fp[idx]) if idx < len(fp) else ""
        return str(fp[idx])
    # Decode from input_ids
    input_ids = batch.batch["input_ids"][idx]
    attention_mask = batch.batch["attention_mask"][idx]
    valid_len = attention_mask.sum().item()
    prompt_str = tokenizer.decode(input_ids[:valid_len], skip_special_tokens=True)
    return prompt_str


def _slice_batch_for_active(batch: DataProto, active_indices: list[int]) -> DataProto:
    """Slice batch by active_indices for first-turn multimodal (use batch data directly)."""
    from copy import deepcopy

    batch_size = len(active_indices)
    batch_dict = batch.batch
    sliced = TensorDict(
        {
            "input_ids": batch_dict["input_ids"][active_indices].clone(),
            "attention_mask": batch_dict["attention_mask"][active_indices].clone(),
            "position_ids": batch_dict["position_ids"][active_indices].clone(),
        },
        batch_size=(batch_size,),
    )
    non_tensor = {}
    for k, v in batch.non_tensor_batch.items():
        if isinstance(v, np.ndarray):
            non_tensor[k] = np.array([v[i] for i in active_indices], dtype=object)
        else:
            non_tensor[k] = v
    return DataProto(batch=sliced, non_tensor_batch=non_tensor)


def run_rl2f_multiturn_loop(
    batch: DataProto,
    max_turns: int,
    max_prompt_length: int,
    max_response_length: int,
    tokenizer,
    processor,
    apply_chat_template_kwargs: dict,
    prompt_key: str,
    reward_fn,
    actor_rollout_wg,
    student_temperature: float = 0.7,
    teacher_temperature: float = 0.7,
    teacher_model: str | None = None,
) -> tuple[list[PPOTrajectory], dict[str, Any], DataProto]:
    """
    Run the RL²F multi-turn loop for a batch of problems.

    For each sample: problem -> student gen -> verify -> if wrong: teacher feedback -> student retry.
    Collects PPO trajectories: all responses with rewards (1=correct, 0=wrong).

    Returns:
        trajectories: List of PPOTrajectory for PPO/GRPO update
        metrics: Dict of metrics (e.g., turns_total, trajectories_collected)
        gen_batch: Last gen batch for metrics
    """
    batch_size = batch.batch.batch_size[0]
    device = batch.batch["input_ids"].device

    # Per-sample state: wrong_responses list, correct_response (when found)
    sample_states: list[dict] = []
    for i in range(batch_size):
        sample_states.append({"wrong_responses": [], "correct_response": None})

    problems = []
    ground_truths = []
    data_sources = []
    reward_model_meta = []

    for i in range(batch_size):
        problem = _extract_problem(batch, i, prompt_key, tokenizer)
        rm = batch.non_tensor_batch.get("reward_model")
        gt = ""
        if rm is not None:
            rmi = rm[i]
            if isinstance(rmi, dict):
                gt = rmi.get("ground_truth", "") or ""
            elif hasattr(rmi, "get"):
                gt = rmi.get("ground_truth", "") or ""
        ds = batch.non_tensor_batch.get("data_source", np.array(["unknown"] * batch_size))
        ds_val = ds[i] if hasattr(ds, "__getitem__") else "unknown"
        if isinstance(ds_val, np.ndarray):
            ds_val = str(ds_val) if ds_val.size else "unknown"
        problems.append(problem)
        ground_truths.append(gt)
        data_sources.append(ds_val)
        reward_model_meta.append(rm[i] if rm is not None else {"ground_truth": gt})

    compute_score_fn = getattr(reward_fn, "compute_score", None)
    if compute_score_fn is None:
        raise ValueError("reward_fn must have compute_score for RL2F verification")

    trajectories: list[PPOTrajectory] = []
    metrics: dict[str, Any] = {"rl2f/turns_total": 0, "rl2f/trajectories_collected": 0}

    # Per-sample multi_modal_data (images) for retries
    batch_multi_modal = batch.non_tensor_batch.get("multi_modal_data")
    multi_modal_per_sample = []
    if batch_multi_modal is not None:
        for i in range(batch_size):
            mm = batch_multi_modal[i]
            imgs = mm.get("image", []) if isinstance(mm, dict) else []
            multi_modal_per_sample.append(imgs)
    else:
        multi_modal_per_sample = [[]] * batch_size

    # Initial student prompts: just the problem (for text-only; multimodal uses batch slice)
    student_prompts: list[list[dict]] = [[{"role": "user", "content": p}] for p in problems]
    active_indices = list(range(batch_size))
    turn = 0
    gen_batch = None

    while turn < max_turns and active_indices:
        use_batch_slice = (
            turn == 0
            and batch_multi_modal is not None
            and batch_size == len(active_indices)
            and all(i == active_indices[i] for i in range(batch_size))
        )

        if use_batch_slice:
            gen_batch = _slice_batch_for_active(batch, active_indices)
        else:
            active_messages = [student_prompts[i] for i in active_indices]
            active_rm = [reward_model_meta[i] for i in active_indices]
            active_ds = [data_sources[i] for i in active_indices]
            active_images = [multi_modal_per_sample[i] for i in active_indices]
            has_images = any(imgs for imgs in active_images)
            gen_batch = _messages_to_dataproto(
                messages_list=active_messages,
                tokenizer=tokenizer,
                processor=processor,
                max_prompt_length=max_prompt_length,
                apply_chat_template_kwargs=apply_chat_template_kwargs,
                reward_model_meta=active_rm,
                data_sources=active_ds,
                images_list=active_images if has_images else None,
            )

        gen_batch.meta_info = {
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id,
            "do_sample": True,
            "temperature": student_temperature
        }

        gen_output = actor_rollout_wg.generate_sequences(gen_batch)
        # in vllm_rollout_spmd.py, the generate_sequences input_ids becomes the whole sentences, including the prompt and the response
        gen_batch = gen_output

        prompt_ids = gen_batch.batch["prompts"]
        response_ids = gen_batch.batch["responses"]
        attention_mask = gen_batch.batch["attention_mask"]
        prompt_len = prompt_ids.shape[1]
        resp_len = response_ids.shape[1]
        rollout_log_probs = gen_batch.batch.get("rollout_log_probs")

        metrics["rl2f/turns_total"] += len(active_indices)

        next_active = []
        for local_idx, global_idx in enumerate(active_indices):
            valid_len = int(attention_mask[local_idx, prompt_len:].sum().item())
            resp_ids = response_ids[local_idx][:valid_len].clone()
            response_str = tokenizer.decode(resp_ids, skip_special_tokens=True)
            gt = ground_truths[global_idx]
            ds = data_sources[global_idx]

            is_correct, _ = verify_response(
                compute_score_fn=compute_score_fn,
                response_str=response_str,
                ground_truth=gt,
                data_source=ds,
                extra_info={},
            )

            reward = 1.0 if is_correct else 0.0
            full_input = torch.cat([prompt_ids[local_idx].clone(), response_ids[local_idx].clone()], dim=-1)
            full_attn = torch.cat(
                [
                    attention_mask[local_idx, :prompt_len].clone(),
                    torch.ones(resp_len, dtype=attention_mask.dtype, device=device),
                ],
                dim=-1,
            )
            resp_padded = response_ids[local_idx].clone()
            rlp = rollout_log_probs[local_idx].clone() if rollout_log_probs is not None else None

            trajectories.append(
                PPOTrajectory(
                    input_ids=full_input,
                    attention_mask=full_attn,
                    position_ids=gen_batch.batch["position_ids"][local_idx].clone(),
                    prompts=prompt_ids[local_idx].clone(),
                    responses=resp_padded,
                    prompt_len=prompt_len,
                    resp_valid_len=valid_len,
                    reward=reward,
                    rollout_log_probs=rlp,
                    uid=global_idx,
                )
            )

            state = sample_states[global_idx]
            if is_correct:
                state["correct_response"] = (full_input, full_attn, resp_padded, prompt_len)
            else:
                state["wrong_responses"].append((full_input, full_attn, resp_padded, prompt_len))

                problem = problems[global_idx]
                images_for_teacher = multi_modal_per_sample[global_idx]

                if teacher_model:
                    from recipe.rl2f.teacher import call_api_teacher

                    teacher_feedback = call_api_teacher(
                        problem=problem,
                        student_response=response_str,
                        ground_truth=gt,
                        images=images_for_teacher if images_for_teacher else None,
                        model_name=teacher_model,
                        temperature=teacher_temperature,
                    )
                else:
                    teacher_messages = build_teacher_prompt(problem, response_str, gt)
                    teacher_batch = _messages_to_dataproto(
                        messages_list=[teacher_messages],
                        tokenizer=tokenizer,
                        processor=processor,
                        max_prompt_length=max_prompt_length,
                        apply_chat_template_kwargs=apply_chat_template_kwargs,
                        reward_model_meta=[reward_model_meta[global_idx]],
                        data_sources=[data_sources[global_idx]],
                    )
                    teacher_batch.meta_info = {
                        "eos_token_id": tokenizer.eos_token_id,
                        "pad_token_id": tokenizer.pad_token_id,
                        "do_sample": True,
                        "temperature": teacher_temperature,
                    }
                    teacher_out = actor_rollout_wg.generate_sequences(teacher_batch)
                    t_resp = teacher_out.batch["responses"][0]
                    t_valid = int(teacher_out.batch["attention_mask"][0, prompt_len:].sum().item())
                    teacher_feedback = tokenizer.decode(t_resp[:t_valid], skip_special_tokens=True)

                conv_history = []
                sp = student_prompts[global_idx]
                j = 1
                while j < len(sp):
                    if sp[j].get("role") == "assistant":
                        stud = sp[j].get("content", "")
                        j += 1
                        if j < len(sp) and "Teacher feedback:" in str(sp[j].get("content", "")):
                            fb = str(sp[j]["content"]).replace("Teacher feedback:", "").strip()
                            conv_history.append((stud, fb))
                        j += 1
                    else:
                        j += 1
                conv_history.append((response_str, teacher_feedback))

                next_prompt = build_student_prompt_with_feedback(
                    problem, conv_history, images=multi_modal_per_sample[global_idx] or None
                )
                student_prompts[global_idx] = next_prompt
                next_active.append(global_idx)

        active_indices = next_active
        turn += 1

    metrics["rl2f/trajectories_collected"] = len(trajectories)

    if gen_batch is None:
        gen_batch = DataProto.from_dict(
            tensors={
                "input_ids": batch.batch["input_ids"][:0],
                "attention_mask": batch.batch["attention_mask"][:0],
                "position_ids": batch.batch["position_ids"][:0],
            },
            meta_info={},
        )
    return trajectories, metrics, gen_batch


def rl2f_trajectories_to_ppo_batch(
    trajectories: list[PPOTrajectory],
    max_prompt_length: int,
    max_response_length: int,
    pad_token_id: int,
) -> DataProto | None:
    """
    Convert RL2F trajectories to a DataProto for PPO/GRPO update_actor.

    Pads sequences to uniform length, builds token_level_rewards (reward broadcast
    to all assistant tokens), response_mask, and uid for GRPO grouping.
    """
    if not trajectories:
        return None

    # Pad to max lengths
    max_seq_len = max(t.input_ids.shape[0] for t in trajectories)
    max_prompt_len = max(t.prompt_len for t in trajectories)
    max_resp_len = max(t.responses.shape[0] for t in trajectories)

    input_ids_list = []
    attention_mask_list = []
    position_ids_list = []
    prompts_list = []
    responses_list = []
    token_level_rewards_list = []
    response_mask_list = []
    old_log_probs_list = []
    uid_list = []

    for t in trajectories:
        seq_len = t.input_ids.shape[0]
        resp_len = t.responses.shape[0]
        valid_len = t.resp_valid_len
        # Left-pad input_ids, attention_mask, position_ids to max_seq_len
        pad_left = max_seq_len - seq_len
        input_ids = torch.nn.functional.pad(
            t.input_ids.unsqueeze(0), (pad_left, 0), value=pad_token_id
        ).squeeze(0)
        attention_mask = torch.nn.functional.pad(
            t.attention_mask.unsqueeze(0), (pad_left, 0), value=0
        ).squeeze(0)
        if t.position_ids.dim() == 1:
            pos_pad = torch.zeros(pad_left, dtype=t.position_ids.dtype, device=t.position_ids.device)
            position_ids = torch.cat([pos_pad, t.position_ids])
        else:
            pos_pad = torch.zeros(
                (t.position_ids.shape[0], pad_left),
                dtype=t.position_ids.dtype,
                device=t.position_ids.device,
            )
            position_ids = torch.cat([pos_pad, t.position_ids], dim=-1)

        # Pad prompts and responses to max
        prompt_pad = max_prompt_len - t.prompt_len
        prompts = torch.nn.functional.pad(
            t.prompts.unsqueeze(0), (prompt_pad, 0), value=pad_token_id
        ).squeeze(0)
        resp_pad = max_resp_len - resp_len
        responses = torch.nn.functional.pad(
            t.responses.unsqueeze(0), (0, resp_pad), value=pad_token_id
        ).squeeze(0)

        # response_mask: 1 for valid response tokens only (not padding)
        resp_mask = torch.zeros(max_resp_len, device=t.responses.device, dtype=torch.float32)
        resp_mask[:valid_len] = 1.0

        # token_level_rewards: reward broadcast to valid response tokens (outcome reward)
        token_rewards = torch.zeros(max_resp_len, device=t.responses.device, dtype=torch.float32)
        token_rewards[:valid_len] = t.reward

        # old_log_probs: from rollout or zeros (recomputed by actor in trainer)
        if t.rollout_log_probs is not None and t.rollout_log_probs.shape[0] >= valid_len:
            rlp = t.rollout_log_probs[:valid_len]
            old_lp = torch.nn.functional.pad(
                rlp.unsqueeze(0), (0, max_resp_len - valid_len), value=0.0
            ).squeeze(0)
        else:
            old_lp = torch.zeros(max_resp_len, device=t.responses.device, dtype=torch.float32)

        input_ids_list.append(input_ids)
        attention_mask_list.append(attention_mask)
        position_ids_list.append(position_ids)
        prompts_list.append(prompts)
        responses_list.append(responses)
        token_level_rewards_list.append(token_rewards)
        response_mask_list.append(resp_mask)
        old_log_probs_list.append(old_lp)
        uid_list.append(t.uid)

    batch = TensorDict(
        {
            "input_ids": torch.stack(input_ids_list, dim=0),
            "attention_mask": torch.stack(attention_mask_list, dim=0),
            "position_ids": torch.stack(position_ids_list, dim=0),
            "prompts": torch.stack(prompts_list, dim=0),
            "responses": torch.stack(responses_list, dim=0),
            "token_level_rewards": torch.stack(token_level_rewards_list, dim=0),
            "token_level_scores": torch.stack(token_level_rewards_list, dim=0),
            "response_mask": torch.stack(response_mask_list, dim=0),
            "old_log_probs": torch.stack(old_log_probs_list, dim=0),
        },
        batch_size=(len(trajectories),),
    )
    if any(t.rollout_log_probs is not None for t in trajectories):
        batch["rollout_log_probs"] = torch.stack(old_log_probs_list, dim=0)

    non_tensor = {"uid": np.array(uid_list, dtype=np.int64)}
    return DataProto(batch=batch, non_tensor_batch=non_tensor)
