"""Load held-out eval examples (prefers val.jsonl; falls back to DB)."""

from __future__ import annotations

import json
from pathlib import Path

from ..config import settings


def load_eval_examples(n: int | None = None) -> list[dict]:
    """Each example: {task, instruction, input, output(reference), facts}."""
    val = settings.dataset_abspath / "val.jsonl"
    if not val.exists():
        raise FileNotFoundError(
            f"{val} not found. Build a dataset first: `nba-analyst build-dataset`."
        )
    examples = []
    with val.open() as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    if n:
        examples = examples[:n]
    return examples


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
