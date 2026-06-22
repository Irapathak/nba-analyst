"""QLoRA fine-tuning of Llama 3.1 8B on the NBA analysis dataset.

Run on a GPU (Colab T4/A100 works) after installing the train extra:
    pip install -e '.[train]'
    nba-analyst train --epochs 3

Tracks loss curves and eval loss to Weights & Biases. Saves a LoRA adapter to
`output_dir` that the eval suite and API load on top of the base model.

Overfitting guardrails baked in: held-out eval loss logged every `eval_steps`,
cosine LR decay, weight-token-only loss via DataCollatorForCompletionOnlyLM,
small LoRA rank, and `save_total_limit` to keep the best checkpoints.
"""

from __future__ import annotations

import os

from rich.console import Console

from .config import TrainConfig

console = Console()


def run_training(
    config_path: str | None = None,
    base_model: str | None = None,
    epochs: float | None = None,
) -> str:
    cfg = TrainConfig.from_yaml(config_path) if config_path else TrainConfig()
    if base_model:
        cfg.base_model = base_model
    if epochs:
        cfg.epochs = epochs

    # Heavy imports kept inside the function so the CLI/base install stays light.
    import torch
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )
    from trl import DataCollatorForCompletionOnlyLM, SFTConfig, SFTTrainer

    from .data import load_sft_dataset

    if cfg.report_to == "wandb":
        os.environ.setdefault("WANDB_PROJECT", cfg.wandb_project)

    console.print(f"[bold]Loading base model:[/bold] {cfg.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    quant_config = None
    if cfg.load_in_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if cfg.bf16 else torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        quantization_config=quant_config,
        device_map="auto",
        torch_dtype=torch.bfloat16 if cfg.bf16 else torch.float16,
    )
    model.config.use_cache = False
    if cfg.load_in_4bit:
        model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    train_ds, val_ds = load_sft_dataset(cfg.train_file, cfg.val_file, tokenizer)
    console.print(f"train={len(train_ds)}  val={len(val_ds)}")

    # Train only on the assistant's tokens (mask the prompt) to avoid the model
    # memorizing the stat sheet and to focus learning on the analysis style.
    response_template = "<|start_header_id|>assistant<|end_header_id|>"
    collator = DataCollatorForCompletionOnlyLM(
        response_template=response_template, tokenizer=tokenizer
    )

    sft_config = SFTConfig(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.per_device_batch_size,
        per_device_eval_batch_size=cfg.per_device_batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        lr_scheduler_type=cfg.lr_scheduler,
        max_grad_norm=cfg.max_grad_norm,
        optim=cfg.optim,
        bf16=cfg.bf16,
        logging_steps=cfg.logging_steps,
        eval_strategy=cfg.eval_strategy,
        eval_steps=cfg.eval_steps,
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=cfg.seed,
        max_seq_length=cfg.max_seq_len,
        dataset_text_field="text",
        packing=False,
        report_to=[cfg.report_to] if cfg.report_to != "none" else [],
        run_name="llama3-nba-qlora",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        peft_config=peft_config,
        data_collator=collator,
    )

    console.print("[bold green]Starting training[/bold green]")
    trainer.train()
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    console.print(f"[green]Saved adapter to[/green] {cfg.output_dir}")
    return cfg.output_dir
