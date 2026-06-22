"""Side-by-side base vs fine-tuned generation for a single prompt/stat sheet."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel

from ..config import settings
from ..data.templates import INSTRUCTIONS
from ..inference import ModelClient
from ..training.prompts import build_messages

console = Console()


def compare_one(prompt: str, adapter_path: str | None = None, task: str = "game_analysis") -> dict:
    instruction = INSTRUCTIONS.get(task, INSTRUCTIONS["game_analysis"])
    messages = build_messages(instruction, prompt)

    if settings.backend == "stub":
        base_client, tuned_client = ModelClient(style="base"), ModelClient(style="tuned")
    else:
        base_client = ModelClient(adapter_path="")
        tuned_client = ModelClient(adapter_path=adapter_path or settings.adapter_path)

    base = base_client.generate(messages)
    tuned = tuned_client.generate(messages)

    console.print(Panel(base.text, title=f"BASE ({base.model})", border_style="red"))
    console.print(Panel(tuned.text, title=f"FINE-TUNED ({tuned.model})", border_style="green"))
    return {"base": base.text, "tuned": tuned.text}
