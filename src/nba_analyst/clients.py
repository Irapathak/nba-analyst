"""Thin wrapper around any OpenAI-compatible chat endpoint.

Used by the teacher (dataset distillation) and the LLM-as-judge (evals). Works
with OpenAI, or any compatible server (vLLM, Together, Ollama's openai shim)
via OPENAI_BASE_URL.
"""

from __future__ import annotations

import os
from functools import lru_cache


class LLMUnavailable(RuntimeError):
    pass


@lru_cache
def _client():
    try:
        from openai import OpenAI  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover
        raise LLMUnavailable("openai package not installed (pip install '.[eval]')") from exc

    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL") or None
    if not api_key and not base_url:
        raise LLMUnavailable("Set OPENAI_API_KEY (and optionally OPENAI_BASE_URL)")
    return OpenAI(api_key=api_key or "sk-noauth", base_url=base_url)


def is_available() -> bool:
    try:
        _client()
        return True
    except LLMUnavailable:
        return False


def chat(
    messages: list[dict],
    model: str,
    temperature: float = 0.3,
    max_tokens: int = 600,
    response_format: dict | None = None,
) -> str:
    kwargs = dict(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
    if response_format:
        kwargs["response_format"] = response_format
    resp = _client().chat.completions.create(**kwargs)
    return resp.choices[0].message.content or ""
