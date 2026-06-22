"""Business logic: request -> stat sheet (from DB facts) -> model analysis."""

from __future__ import annotations

from fastapi import HTTPException, status

from ..data import db
from ..data import facts as F
from ..inference import ModelClient, get_default_client
from ..training.prompts import messages_for_task
from .schemas import AnalyzeRequest, GameSummary, Task


def _client() -> ModelClient:
    return get_default_client()


def db_game_count() -> int:
    try:
        with db.connect() as conn:
            return db.count(conn, "games")
    except Exception:  # noqa: BLE001
        return 0


def build_stat_sheet(req: AnalyzeRequest) -> str:
    with db.connect() as conn:
        if req.task == Task.player_comparison:
            a = F.player_season_facts(conn, req.player)
            b = F.player_season_facts(conn, req.player_b)
            if not a or not b:
                missing = req.player if not a else req.player_b
                raise HTTPException(status.HTTP_404_NOT_FOUND, f"No data for player '{missing}'")
            return F.format_player_compare_stats(a, b)

        gf = F.game_facts(conn, req.game_id)
        if not gf:
            raise HTTPException(
                status.HTTP_404_NOT_FOUND,
                f"Game '{req.game_id}' not found. Ingest it first or try a known game_id "
                f"(see GET /games).",
            )
        return F.format_game_stats(gf)


def generate_analysis(req: AnalyzeRequest) -> dict:
    stat_sheet = build_stat_sheet(req)
    messages = messages_for_task(req.task.value, stat_sheet)
    result = _client().generate(messages, max_new_tokens=req.max_new_tokens)
    return {
        "analysis": result.text,
        "stat_sheet": stat_sheet,
        "model": result.model,
        "backend": result.backend,
    }


def list_games(limit: int = 25) -> list[GameSummary]:
    out: list[GameSummary] = []
    with db.connect() as conn:
        for gid in F.list_game_ids(conn, limit=limit):
            gf = F.game_facts(conn, gid)
            if gf:
                out.append(
                    GameSummary(
                        game_id=gid,
                        matchup=gf["matchup"],
                        date=gf["date"],
                        final_score=gf["final_score"],
                    )
                )
    return out


def list_players(limit: int = 50) -> list[str]:
    with db.connect() as conn:
        return F.all_player_names(conn, min_games=1)[:limit]
