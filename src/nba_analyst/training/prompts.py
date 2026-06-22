"""Prompt assembly shared across training, eval, and serving.

Keeping this dependency-free (no torch/transformers) means the API and eval
layers can build identical prompts without importing the training stack. When a
real tokenizer is available we defer to its chat template; otherwise we fall
back to the Llama 3.1 instruct format so prompts stay consistent everywhere.
"""

from __future__ import annotations

from ..data.templates import INSTRUCTIONS, SYSTEM_PROMPT

# Llama 3.1 instruct special tokens (used for the manual fallback template).
_BOS = "<|begin_of_text|>"
_SH = "<|start_header_id|>"
_EH = "<|end_header_id|>"
_EOT = "<|eot_id|>"


def build_messages(instruction: str, stat_sheet: str) -> list[dict]:
    """Canonical chat messages for a single analysis request."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{instruction}\n\nSTAT SHEET:\n{stat_sheet}"},
    ]


def messages_for_task(task: str, stat_sheet: str) -> list[dict]:
    instruction = INSTRUCTIONS.get(task, INSTRUCTIONS["game_analysis"])
    return build_messages(instruction, stat_sheet)


def render_llama3_prompt(messages: list[dict], add_generation_prompt: bool = True) -> str:
    """Manual Llama 3.1 instruct rendering (fallback when no tokenizer present)."""
    out = [_BOS]
    for m in messages:
        out.append(f"{_SH}{m['role']}{_EH}\n\n{m['content'].strip()}{_EOT}")
    if add_generation_prompt:
        out.append(f"{_SH}assistant{_EH}\n\n")
    return "".join(out)


def render_prompt(messages: list[dict], tokenizer=None, add_generation_prompt: bool = True) -> str:
    """Prefer the tokenizer's chat template; fall back to the manual one."""
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt
        )
    return render_llama3_prompt(messages, add_generation_prompt=add_generation_prompt)
