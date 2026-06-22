"""Load JSONL pairs and render them into tokenizer-ready text for SFT."""

from __future__ import annotations

from .prompts import render_prompt


def load_sft_dataset(train_file: str, val_file: str, tokenizer):
    """Return (train_ds, val_ds) HuggingFace datasets with a 'text' column.

    The 'text' field is the full conversation (system+user+assistant) rendered
    via the model's chat template, ready for causal-LM SFT.
    """
    from datasets import load_dataset  # local import (datasets is a [train] extra)

    ds = load_dataset(
        "json", data_files={"train": train_file, "validation": val_file}
    )

    def to_text(example):
        messages = example["messages"]
        return {"text": render_prompt(messages, tokenizer=tokenizer, add_generation_prompt=False)}

    ds = ds.map(to_text, remove_columns=[c for c in ds["train"].column_names if c != "text"])
    return ds["train"], ds["validation"]
