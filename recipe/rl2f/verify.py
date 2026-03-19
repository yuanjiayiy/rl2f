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
"""Verification utilities for RL²F - check if student response is correct."""


def verify_response(
    compute_score_fn,
    response_str: str,
    ground_truth: str,
    data_source: str,
    extra_info: dict | None = None,
) -> tuple[bool, float]:
    """Verify if a response is correct using the configured compute_score function.

    Args:
        compute_score_fn: Function (data_source, solution_str, ground_truth, **kwargs) -> score or dict
        response_str: The student's response to verify
        ground_truth: The correct answer
        data_source: Dataset identifier (e.g., "openai/gsm8k")
        extra_info: Optional extra info for compute_score

    Returns:
        (is_correct, score) tuple
    """
    extra_info = extra_info or {}
    result = compute_score_fn(
        data_source=data_source,
        solution_str=response_str,
        ground_truth=ground_truth,
        extra_info=extra_info,
    )
    if isinstance(result, dict):
        score = result.get("score", result.get("acc", 0.0))
        is_correct = bool(result.get("acc", result.get("score", 0) > 0))
    else:
        score = float(result)
        is_correct = score > 0
    return is_correct, score
