"""Training hyperparameters (dataclass + optional YAML override)."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

from ..config import settings


@dataclass
class TrainConfig:
    # Model / data
    base_model: str = settings.base_model
    train_file: str = "datasets/train.jsonl"
    val_file: str = "datasets/val.jsonl"
    output_dir: str = "outputs/llama3-nba-qlora"
    max_seq_len: int = 1024

    # QLoRA / LoRA
    load_in_4bit: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]
    )

    # Optimization
    epochs: float = 3.0
    per_device_batch_size: int = 2
    grad_accum: int = 8
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    lr_scheduler: str = "cosine"
    max_grad_norm: float = 0.3
    optim: str = "paged_adamw_8bit"
    bf16: bool = True

    # Logging / eval / saving
    logging_steps: int = 5
    eval_strategy: str = "steps"
    eval_steps: int = 20
    save_steps: int = 50
    save_total_limit: int = 2
    seed: int = 42

    # Tracking
    wandb_project: str = "nba-analyst-llm"
    report_to: str = "wandb"  # "wandb" or "none"

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainConfig:
        import yaml  # local import: only needed when a YAML config is used

        data = yaml.safe_load(Path(path).read_text()) or {}
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})
