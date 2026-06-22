"""Assemble instruction-tuning pairs: structured stats in -> expert analysis out.

Produces three task types:
  - game_analysis        : recap/analysis from a game's box score
  - player_comparison    : argue who had the stronger stretch
  - predictive_commentary: forward-looking prediction for the winner

Each record carries a compact `facts` blob so the eval suite can check the
generated text against objective ground truth (factual accuracy / hallucination).

Output: chat-formatted JSONL splits in `datasets/` ready for TRL SFTTrainer.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from rich.console import Console

from ..config import settings
from . import db, templates
from . import facts as F

console = Console()


@dataclass
class Record:
    id: str
    task: str
    instruction: str
    input: str
    output: str
    facts: dict
    messages: list[dict]


def _checkable_facts_for_game(facts: dict) -> dict:
    """Minimal objective facts the eval suite verifies against free text."""
    return {
        "winner": facts["winner"],
        "loser": facts["loser"],
        "home_abbr": facts["home"]["abbr"],
        "away_abbr": facts["away"]["abbr"],
        "home_pts": facts["home"]["pts"],
        "away_pts": facts["away"]["pts"],
        "margin": facts["margin"],
        "top_scorer": facts["top_scorer"],
        "valid_players": [p["player_name"] for p in facts["players"]],
        "valid_team_abbrs": [facts["home"]["abbr"], facts["away"]["abbr"]],
        "numbers": sorted(
            {facts["home"]["pts"], facts["away"]["pts"], facts["margin"]}
            | {p["pts"] for p in facts["players"][:6]}
            | {p["reb"] for p in facts["players"][:6]}
            | {p["ast"] for p in facts["players"][:6]}
        ),
    }


def _make_message(instruction: str, stat_sheet: str, output: str) -> list[dict]:
    return [
        {"role": "system", "content": templates.SYSTEM_PROMPT},
        {"role": "user", "content": f"{instruction}\n\nSTAT SHEET:\n{stat_sheet}"},
        {"role": "assistant", "content": output},
    ]


def build(
    use_teacher: bool = False,
    teacher_model: str | None = None,
    val_frac: float = 0.1,
    max_games: int | None = None,
    seed: int = 13,
) -> dict:
    rng = random.Random(seed)
    teacher_model = teacher_model or settings.judge_model
    records: list[Record] = []

    target_fn = _resolve_target_fn(use_teacher, teacher_model)

    with db.connect() as conn:
        game_ids = F.list_game_ids(conn, limit=max_games)
        if not game_ids:
            raise RuntimeError("No games in DB. Run `ingest` or `synth` first.")

        player_facts_cache: dict[str, dict] = {}

        for gid in game_ids:
            gf = F.game_facts(conn, gid)
            if not gf:
                continue
            sheet = F.format_game_stats(gf)

            # 1) Game analysis
            out = target_fn(
                templates.INSTRUCTIONS["game_analysis"],
                sheet,
                lambda gf=gf: templates.game_analysis_target(gf, rng),
            )
            records.append(
                Record(
                    id=f"{gid}:game_analysis",
                    task="game_analysis",
                    instruction=templates.INSTRUCTIONS["game_analysis"],
                    input=sheet,
                    output=out,
                    facts=_checkable_facts_for_game(gf),
                    messages=_make_message(templates.INSTRUCTIONS["game_analysis"], sheet, out),
                )
            )

            # 2) Predictive commentary
            out_p = target_fn(
                templates.INSTRUCTIONS["predictive_commentary"],
                sheet,
                lambda gf=gf: templates.predictive_commentary_target(gf, rng),
            )
            records.append(
                Record(
                    id=f"{gid}:predictive_commentary",
                    task="predictive_commentary",
                    instruction=templates.INSTRUCTIONS["predictive_commentary"],
                    input=sheet,
                    output=out_p,
                    facts=_checkable_facts_for_game(gf),
                    messages=_make_message(
                        templates.INSTRUCTIONS["predictive_commentary"], sheet, out_p
                    ),
                )
            )

        # 3) Player comparisons (sample pairs of players with enough games)
        names = F.all_player_names(conn, min_games=3)
        rng.shuffle(names)
        n_pairs = min(len(records) // 2, len(names) // 2)
        for i in range(n_pairs):
            a_name, b_name = names[2 * i], names[2 * i + 1]
            a = player_facts_cache.setdefault(a_name, F.player_season_facts(conn, a_name))
            b = player_facts_cache.setdefault(b_name, F.player_season_facts(conn, b_name))
            if not a or not b:
                continue
            sheet = F.format_player_compare_stats(a, b)
            out = target_fn(
                templates.INSTRUCTIONS["player_comparison"],
                sheet,
                lambda a=a, b=b: templates.player_comparison_target(a, b, rng),
            )
            records.append(
                Record(
                    id=f"compare:{a_name}|{b_name}",
                    task="player_comparison",
                    instruction=templates.INSTRUCTIONS["player_comparison"],
                    input=sheet,
                    output=out,
                    facts={
                        "player_a": a,
                        "player_b": b,
                        "valid_players": [a_name, b_name],
                    },
                    messages=_make_message(templates.INSTRUCTIONS["player_comparison"], sheet, out),
                )
            )

    rng.shuffle(records)
    n_val = max(1, int(len(records) * val_frac))
    val, train = records[:n_val], records[n_val:]

    out_dir = settings.dataset_abspath
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "train.jsonl", train)
    _write_jsonl(out_dir / "val.jsonl", val)

    summary = {
        "total": len(records),
        "train": len(train),
        "val": len(val),
        "by_task": _task_counts(records),
        "used_teacher": use_teacher,
        "out_dir": str(out_dir),
    }
    console.print(summary)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _resolve_target_fn(use_teacher: bool, teacher_model: str):
    """Return f(instruction, sheet, fallback) -> output string."""
    if not use_teacher:
        return lambda _instr, _sheet, fallback: fallback()

    from .teacher import teacher_analysis  # local import keeps base install light

    def fn(instruction: str, sheet: str, fallback):
        try:
            text = teacher_analysis(instruction, sheet, teacher_model)
            return text or fallback()
        except Exception as exc:  # noqa: BLE001
            console.print(f"[yellow]teacher fell back to template: {exc}[/yellow]")
            return fallback()

    return fn


def _write_jsonl(path: Path, records: list[Record]) -> None:
    with path.open("w") as f:
        for r in records:
            f.write(json.dumps(asdict(r)) + "\n")


def _task_counts(records: list[Record]) -> dict:
    counts: dict[str, int] = {}
    for r in records:
        counts[r.task] = counts.get(r.task, 0) + 1
    return counts
