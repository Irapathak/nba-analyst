"""Run the full eval suite: base vs fine-tuned, objective + LLM-judge metrics.

Produces a JSON report with before/after aggregates and per-example detail, plus
a console table. The same metrics run whether the backend is a real model ("hf"/
"openai") or the offline "stub" (which simulates a base vs tuned delta so the
pipeline is demonstrable without a GPU).
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from rich.console import Console
from rich.table import Table

from ..config import settings
from ..inference import ModelClient
from ..training.prompts import build_messages
from . import judge as judge_mod
from . import metrics as M
from .datasets import load_eval_examples

console = Console()


def _make_clients(adapter_path: str | None):
    """Return (base_client, tuned_client) appropriate for the active backend."""
    if settings.backend == "stub":
        return ModelClient(style="base"), ModelClient(style="tuned")
    base = ModelClient(adapter_path="")  # base model, no adapter
    tuned = ModelClient(adapter_path=adapter_path or settings.adapter_path)
    return base, tuned


def _nan_mean(values: list[float]) -> float | None:
    clean = [v for v in values if v is not None and not math.isnan(v)]
    return round(mean(clean), 4) if clean else None


def run_eval_suite(
    n: int = 40,
    adapter_path: str | None = None,
    use_judge: bool = True,
    report_path: str = "reports/eval_report.json",
    seed: int = 0,
) -> dict:
    rng = random.Random(seed)
    examples = load_eval_examples(n)
    base_client, tuned_client = _make_clients(adapter_path)

    judge_available = use_judge and _judge_ready()
    if use_judge and not judge_available:
        console.print("[yellow]LLM judge unavailable (no OPENAI_API_KEY) — skipping judge metrics.[/yellow]")

    per_example = []
    for ex in examples:
        messages = build_messages(ex["instruction"], ex["input"])
        base_text = base_client.generate(messages).text
        tuned_text = tuned_client.generate(messages).text

        base_m = M.evaluate_example(base_text, ex["output"], ex["facts"])
        tuned_m = M.evaluate_example(tuned_text, ex["output"], ex["facts"])

        row = {
            "id": ex["id"],
            "task": ex["task"],
            "base": {"text": base_text, **asdict(base_m)},
            "tuned": {"text": tuned_text, **asdict(tuned_m)},
        }

        if judge_available:
            row["judge"] = {
                "base": judge_mod.score_analysis(ex["input"], base_text),
                "tuned": judge_mod.score_analysis(ex["input"], tuned_text),
                "pairwise": judge_mod.pairwise(ex["input"], base_text, tuned_text, rng=rng),
            }
        per_example.append(row)

    summary = _aggregate(per_example, judge_available)
    report = {
        "summary": summary,
        "config": {
            "n": len(examples),
            "backend": settings.backend,
            "base_model": settings.base_model,
            "adapter_path": adapter_path or settings.adapter_path,
            "judge_model": settings.judge_model if judge_available else None,
        },
        "examples": per_example,
    }

    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    _print_summary(summary)
    console.print(f"[green]Wrote report to[/green] {out}")
    _maybe_plot(summary, out.with_suffix(".png"))
    return report


def _aggregate(rows: list[dict], judge_available: bool) -> dict:
    def col(side: str, key: str) -> list[float]:
        return [r[side][key] for r in rows]

    summary: dict = {"n": len(rows)}
    for metric in ("factual_accuracy", "number_grounding", "hallucination_rate", "rouge_l",
                   "winner_correct", "score_correct", "top_scorer_mentioned"):
        b, t = _nan_mean(col("base", metric)), _nan_mean(col("tuned", metric))
        summary[metric] = {
            "base": b,
            "tuned": t,
            "delta": (round(t - b, 4) if (b is not None and t is not None) else None),
        }

    if judge_available:
        jb = _nan_mean([r["judge"]["base"]["overall"] for r in rows])
        jt = _nan_mean([r["judge"]["tuned"]["overall"] for r in rows])
        prefs = [r["judge"]["pairwise"]["preferred"] for r in rows]
        n = len(prefs) or 1
        summary["judge_overall"] = {"base": jb, "tuned": jt,
                                    "delta": (round(jt - jb, 4) if jb and jt else None)}
        summary["expert_preference"] = {
            "tuned_win_rate": round(prefs.count("tuned") / n, 4),
            "base_win_rate": round(prefs.count("base") / n, 4),
            "tie_rate": round(prefs.count("tie") / n, 4),
        }
    return summary


def _print_summary(summary: dict) -> None:
    table = Table(title=f"Eval summary (n={summary['n']})  base → fine-tuned")
    table.add_column("Metric")
    table.add_column("Base", justify="right")
    table.add_column("Fine-tuned", justify="right")
    table.add_column("Δ", justify="right")
    for metric in ("factual_accuracy", "number_grounding", "hallucination_rate", "rouge_l",
                   "winner_correct", "score_correct", "top_scorer_mentioned"):
        m = summary.get(metric)
        if not m:
            continue
        table.add_row(metric, _fmt(m["base"]), _fmt(m["tuned"]), _fmt(m["delta"]))
    if "judge_overall" in summary:
        j = summary["judge_overall"]
        table.add_row("judge_overall (1-5)", _fmt(j["base"]), _fmt(j["tuned"]), _fmt(j["delta"]))
        p = summary["expert_preference"]
        table.add_row("expert pref (tuned win%)", "", _fmt(p["tuned_win_rate"]), "")
    console.print(table)


def _fmt(v) -> str:
    return "-" if v is None else f"{v:.3f}"


def _judge_ready() -> bool:
    from .. import clients

    return clients.is_available()


def _maybe_plot(summary: dict, png_path: Path) -> None:
    # Ensure matplotlib has a writable config/cache dir (avoids hangs in sandboxes
    # or read-only homes while it builds its font cache).
    import os
    import tempfile

    os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="mpl-"))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001 - plotting is best-effort, never block the report
        return
    metrics = ["factual_accuracy", "number_grounding", "rouge_l", "hallucination_rate"]
    base = [summary[m]["base"] or 0 for m in metrics]
    tuned = [summary[m]["tuned"] or 0 for m in metrics]
    x = range(len(metrics))
    plt.figure(figsize=(8, 4.5))
    plt.bar([i - 0.2 for i in x], base, width=0.4, label="base")
    plt.bar([i + 0.2 for i in x], tuned, width=0.4, label="fine-tuned")
    plt.xticks(list(x), metrics, rotation=20, ha="right")
    plt.ylabel("score")
    plt.title("Base vs fine-tuned")
    plt.legend()
    plt.tight_layout()
    plt.savefig(png_path, dpi=120)
    plt.close()
    console.print(f"[green]Wrote chart to[/green] {png_path}")
