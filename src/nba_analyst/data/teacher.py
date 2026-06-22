"""Optional teacher-LLM distillation for higher-quality training targets.

Given the same grounded stat sheet the student will see, ask a strong model to
produce expert analysis. The teacher is explicitly constrained to the provided
numbers to minimize hallucinated targets. Falls back to deterministic templates
if no LLM is configured.
"""

from __future__ import annotations

from .. import clients
from . import templates

_TEACHER_SYSTEM = (
    templates.SYSTEM_PROMPT
    + " Keep it to 4-7 sentences. Be specific and cite the actual numbers from the stat sheet."
)


def teacher_analysis(instruction: str, stat_sheet: str, model: str) -> str:
    messages = [
        {"role": "system", "content": _TEACHER_SYSTEM},
        {"role": "user", "content": f"{instruction}\n\nSTAT SHEET:\n{stat_sheet}"},
    ]
    return clients.chat(messages, model=model, temperature=0.5, max_tokens=400).strip()
