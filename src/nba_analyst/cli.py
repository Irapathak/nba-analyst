"""Unified command-line entrypoint: `nba-analyst <command>`.

Heavy dependencies (torch, transformers, openai) are imported lazily inside
each command so the base CLI works with a minimal install.
"""

from __future__ import annotations

import typer
from rich.console import Console

app = typer.Typer(add_completion=False, help="NBA Analyst LLM toolkit")
console = Console()


@app.command()
def init_db():
    """Create the SQLite schema."""
    from .data import db

    db.init_db()
    console.print(f"[green]Initialized DB at[/green] {db.get_db_path()}")


@app.command()
def synth(
    games: int = typer.Option(60, help="Number of synthetic games to generate"),
    season: str = typer.Option("2023-24"),
    seed: int = typer.Option(7),
):
    """Generate an internally-consistent synthetic dataset (no network needed)."""
    from .data import synthetic

    synthetic.generate(n_games=games, season=season, seed=seed)
    console.print(f"[green]Generated {games} synthetic games[/green]")


@app.command()
def ingest(
    season: str = typer.Option(..., help="NBA season, e.g. 2023-24"),
    max_games: int = typer.Option(None, help="Cap number of games (for quick runs)"),
):
    """Ingest real NBA data via nba_api into SQLite."""
    from .data import ingest as ingest_mod

    ingest_mod.ingest_season(season=season, max_games=max_games)


@app.command()
def build_dataset(
    teacher: bool = typer.Option(False, help="Use a teacher LLM for richer targets (needs OPENAI_API_KEY)"),
    teacher_model: str = typer.Option(None),
    val_frac: float = typer.Option(0.1),
    max_games: int = typer.Option(None),
):
    """Build train/val instruction-tuning JSONL from the DB."""
    from .data import build_dataset as bd

    bd.build(
        use_teacher=teacher,
        teacher_model=teacher_model,
        val_frac=val_frac,
        max_games=max_games,
    )


@app.command()
def train(
    config: str = typer.Option(None, help="Path to a YAML training config (optional)"),
    base_model: str = typer.Option(None),
    epochs: float = typer.Option(None),
):
    """Run QLoRA fine-tuning (requires the [train] extra + a GPU)."""
    from .training.train_qlora import run_training

    run_training(config_path=config, base_model=base_model, epochs=epochs)


@app.command()
def evaluate(
    n: int = typer.Option(40, help="Number of eval examples"),
    adapter: str = typer.Option(None, help="LoRA adapter path for the fine-tuned model"),
    judge: bool = typer.Option(True, help="Use LLM-as-judge (needs OPENAI_API_KEY)"),
    report: str = typer.Option("reports/eval_report.json"),
):
    """Run the eval suite (base vs fine-tuned) and write a report."""
    from .eval.run_eval import run_eval_suite

    run_eval_suite(n=n, adapter_path=adapter, use_judge=judge, report_path=report)


@app.command()
def compare(
    prompt: str = typer.Option(..., help="A stat sheet or instruction to compare on"),
    adapter: str = typer.Option(None),
):
    """Side-by-side base vs fine-tuned generation for a single prompt."""
    from .eval.compare import compare_one

    compare_one(prompt=prompt, adapter_path=adapter)


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0"),
    port: int = typer.Option(8000),
    reload: bool = typer.Option(False),
):
    """Run the FastAPI serving app locally."""
    import uvicorn

    uvicorn.run("nba_analyst.serving.api:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()
