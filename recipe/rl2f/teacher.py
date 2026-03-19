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
Teacher feedback generation for RL²F (Reinforcement Learning with Language Feedback).

The teacher is conditioned on privileged information (ground truth) but must provide
feedback WITHOUT revealing the answer. Uses information asymmetry per the paper.

Supports API-based teachers: Gemini, OpenAI, and OpenRouter.
All API keys are read from os.environ (GEMINI_API_KEY, OPENAI_API_KEY, OPENROUTER_API_KEY).
"""

from __future__ import annotations

import base64
import io
import logging
import os
import time
from typing import Literal, Optional

logger = logging.getLogger(__name__)

TEACHER_SYSTEM_PROMPT = """You are a helpful teacher guiding a student on a reasoning task. The student has attempted the problem but their answer is incorrect.

You have access to the correct answer for reference, but you must NEVER reveal it or give away the solution directly. Your job is to provide constructive feedback that:
1. Points out where the student went wrong (without stating the correct answer)
2. Offers hints or guidance to help them correct their approach
3. Encourages them to try again with a revised strategy

Keep your feedback concise (2-4 sentences). Do not include the correct answer."""

TEACHER_USER_TEMPLATE = """Problem:
{problem}

Student's incorrect attempt:
{student_response}

[Correct answer for your reference only - DO NOT include in your response: {ground_truth}]

Provide helpful feedback to guide the student without revealing the answer:"""


def _pil_to_base64(img) -> str:
    """Convert PIL Image to base64 data URL for OpenAI/OpenRouter."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def _pil_to_bytes(img) -> bytes:
    """Convert PIL Image to PNG bytes."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()


def _detect_provider(model_name: str) -> Literal["gemini", "openai", "openrouter"]:
    """Auto-detect API provider from model name."""
    m = model_name.lower()
    if m.startswith("gemini-"):
        return "gemini"
    if "/" in model_name:
        return "openrouter"
    return "openai"


def _call_gemini(
    user_text: str,
    images: Optional[list],
    model_name: str,
    temperature: float,
    max_retries: int,
    fallback: str,
) -> str:
    """Call Gemini API."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY env var required for Gemini teacher.")
    try:
        from google import genai
        from google.genai import types
    except ImportError as e:
        raise ImportError("pip install google-genai required for Gemini teacher.") from e

    content_parts = [types.Part(text=user_text)]
    if images:
        for img in images:
            try:
                img_bytes = _pil_to_bytes(img) if hasattr(img, "save") else img
                content_parts.append(types.Part.from_bytes(data=img_bytes, mime_type="image/png"))
            except Exception as e:
                logger.warning("Failed to add image to Gemini teacher: %s", e)

    for attempt in range(max_retries):
        try:
            client = genai.Client(api_key=api_key, http_options={"api_version": "v1alpha"})
            response = client.models.generate_content(
                model=model_name,
                contents=[types.Content(parts=content_parts)],
                config=types.GenerateContentConfig(
                    system_instruction=TEACHER_SYSTEM_PROMPT,
                    temperature=temperature,
                ),
            )
            return (response.text or "").strip()
        except Exception as e:
            logger.warning("Gemini API error (attempt %d/%d): %s", attempt + 1, max_retries, e)
            if attempt < max_retries - 1:
                time.sleep(2**attempt)
    return fallback


def _call_openai_compatible(
    user_text: str,
    images: Optional[list],
    model_name: str,
    provider: Literal["openai", "openrouter"],
    temperature: float,
    max_retries: int,
    fallback: str,
) -> str:
    """Call OpenAI or OpenRouter API (OpenAI-compatible)."""
    if provider == "openrouter":
        api_key = os.environ.get("OPENROUTER_API_KEY")
        base_url = "https://openrouter.ai/api/v1"
    else:
        api_key = os.environ.get("OPENAI_API_KEY")
        base_url = None
    if not api_key:
        raise ValueError(f"{'OPENROUTER' if provider == 'openrouter' else 'OPENAI'}_API_KEY env var required.")

    try:
        from openai import OpenAI
    except ImportError as e:
        raise ImportError("pip install openai required for OpenAI/OpenRouter teacher.") from e

    content: list[dict] = [{"type": "text", "text": user_text}]
    if images:
        for img in images:
            try:
                url = _pil_to_base64(img) if hasattr(img, "save") else img
                content.append({"type": "image_url", "image_url": {"url": url}})
            except Exception as e:
                logger.warning("Failed to add image to teacher: %s", e)

    client = OpenAI(api_key=api_key, base_url=base_url)
    messages = [
        {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=temperature,
            )
            text = (response.choices[0].message.content or "").strip()
            return text
        except Exception as e:
            logger.warning("%s API error (attempt %d/%d): %s", provider, attempt + 1, max_retries, e)
            if attempt < max_retries - 1:
                time.sleep(2**attempt)
    return fallback


def call_api_teacher(
    problem: str,
    student_response: str,
    ground_truth: str,
    images: Optional[list] = None,
    model_name: str = "gemini-3-flash-preview",
    provider: Optional[Literal["gemini", "openai", "openrouter"]] = None,
    temperature: float = 0.7,
    max_retries: int = 3,
) -> str:
    """
    Call an API-based teacher to generate feedback for an incorrect student response.

    Supports Gemini, OpenAI, and OpenRouter. API keys from os.environ:
    GEMINI_API_KEY, OPENAI_API_KEY, OPENROUTER_API_KEY.

    Args:
        problem: The original problem text
        student_response: The student's incorrect response
        ground_truth: The correct answer (teacher's privileged info)
        images: Optional list of PIL Images for multimodal
        model_name: Model ID (e.g. gemini-3-flash-preview, gpt-4o, openrouter/google/gemini-2.0-flash)
        provider: Override auto-detect: "gemini" | "openai" | "openrouter"
        temperature: Sampling temperature
        max_retries: Max retry attempts
    """
    provider = provider or _detect_provider(model_name)
    user_text = TEACHER_USER_TEMPLATE.format(
        problem=problem[:4000],
        student_response=student_response[:2000],
        ground_truth=ground_truth,
    )
    if provider == "gemini":
        return _call_gemini(user_text, images, model_name, temperature, max_retries, "Please review the problem and try again with a different approach.")
    if provider in ("openai", "openrouter"):
        return _call_openai_compatible(user_text, images, model_name, provider, temperature, max_retries, "Please review the problem and try again with a different approach.")
    raise ValueError(f"Unknown provider: {provider}. Use gemini, openai, or openrouter.")


def build_teacher_prompt(problem: str, student_response: str, ground_truth: str) -> list[dict]:
    """Build chat-formatted prompt for teacher feedback generation.

    Args:
        problem: The original problem/question
        student_response: The student's incorrect response
        ground_truth: The correct answer (teacher's privileged info, must not be revealed)

    Returns:
        List of message dicts in chat format for the model
    """
    user_content = TEACHER_USER_TEMPLATE.format(
        problem=problem,
        student_response=student_response[:2000],  # Truncate very long responses
        ground_truth=ground_truth,
    )
    return [
        {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_student_prompt_with_feedback(
    problem: str,
    conversation_history: list[tuple[str, str]],
    images: Optional[list] = None,
) -> list[dict]:
    """Build prompt for student's next turn, including prior turns and teacher feedback.

    Args:
        problem: The original problem (text)
        conversation_history: List of (student_response, teacher_feedback) tuples from previous turns
        images: Optional list of PIL Images for multimodal (first user message gets these)

    Returns:
        List of message dicts in chat format
    """
    if images:
        # Multimodal: first user content is list with text + image placeholders
        content = [{"type": "text", "text": problem}]
        for _ in images:
            content.append({"type": "image"})
        messages = [{"role": "user", "content": content}]
    else:
        messages = [{"role": "user", "content": problem}]

    for student_resp, teacher_fb in conversation_history:
        messages.append({"role": "assistant", "content": student_resp})
        messages.append(
            {
                "role": "user",
                "content": f"Teacher feedback: {teacher_fb}\n\nPlease try again with the above feedback in mind:",
            }
        )

    return messages
