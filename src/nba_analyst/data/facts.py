"""Extract structured ground-truth facts from the DB.

These functions are the backbone of two things:
  1. Dataset construction (the "stats in" side of each training pair).
  2. The eval suite's factual-accuracy + hallucination checks, which compare a
     model's free-text analysis against these objective facts.
"""

from __future__ import annotations

from typing import Any


def list_game_ids(conn, limit: int | None = None) -> list[str]:
    sql = "SELECT game_id FROM games ORDER BY game_date, game_id"
    if limit:
        sql += f" LIMIT {int(limit)}"
    return [r["game_id"] for r in conn.execute(sql).fetchall()]


def game_facts(conn, game_id: str) -> dict[str, Any] | None:
    """Objective, checkable facts about a single game."""
    g = conn.execute("SELECT * FROM games WHERE game_id = ?", (game_id,)).fetchone()
    if not g:
        return None
    g = dict(g)

    team_box = {
        r["team_id"]: dict(r)
        for r in conn.execute("SELECT * FROM team_box WHERE game_id = ?", (game_id,)).fetchall()
    }
    players = [
        dict(r)
        for r in conn.execute(
            "SELECT * FROM player_box WHERE game_id = ? ORDER BY pts DESC", (game_id,)
        ).fetchall()
    ]

    home_id, away_id = g["home_team_id"], g["away_team_id"]
    winner_abbr = g["home_team_abbr"] if g["winner_team_id"] == home_id else g["away_team_abbr"]
    loser_abbr = g["away_team_abbr"] if g["winner_team_id"] == home_id else g["home_team_abbr"]
    margin = abs(g["home_pts"] - g["away_pts"])

    def top(stat: str, n: int = 1):
        ranked = sorted(players, key=lambda p: (p.get(stat) or 0), reverse=True)
        return [
            {"player": p["player_name"], "team": p["team_abbr"], "value": p.get(stat) or 0}
            for p in ranked[:n]
        ]

    return {
        "game_id": game_id,
        "date": g["game_date"],
        "season": g["season"],
        "matchup": g["matchup"],
        "home": {"abbr": g["home_team_abbr"], "pts": g["home_pts"], "box": team_box.get(home_id, {})},
        "away": {"abbr": g["away_team_abbr"], "pts": g["away_pts"], "box": team_box.get(away_id, {})},
        "winner": winner_abbr,
        "loser": loser_abbr,
        "final_score": f"{g['home_team_abbr']} {g['home_pts']} - {g['away_pts']} {g['away_team_abbr']}",
        "margin": margin,
        "top_scorer": top("pts", 1)[0] if players else None,
        "top_scorers": top("pts", 3),
        "top_rebounder": top("reb", 1)[0] if players else None,
        "top_assist": top("ast", 1)[0] if players else None,
        "players": players,
    }


def player_season_facts(conn, player_name: str) -> dict[str, Any] | None:
    """Per-game averages for a player across everything in the DB."""
    rows = [
        dict(r)
        for r in conn.execute(
            "SELECT * FROM player_box WHERE player_name = ?", (player_name,)
        ).fetchall()
    ]
    if not rows:
        return None
    n = len(rows)

    def avg(stat: str) -> float:
        vals = [r.get(stat) or 0 for r in rows]
        return round(sum(vals) / n, 1)

    return {
        "player": player_name,
        "team": rows[-1]["team_abbr"],
        "games": n,
        "ppg": avg("pts"),
        "rpg": avg("reb"),
        "apg": avg("ast"),
        "spg": avg("stl"),
        "bpg": avg("blk"),
        "topg": avg("tov"),
        "fg_pct": avg("fg_pct"),
        "fg3_pct": avg("fg3_pct"),
        "ft_pct": avg("ft_pct"),
        "mpg": avg("min"),
    }


def all_player_names(conn, min_games: int = 1) -> list[str]:
    rows = conn.execute(
        "SELECT player_name, COUNT(*) AS n FROM player_box GROUP BY player_name HAVING n >= ?",
        (min_games,),
    ).fetchall()
    return [r["player_name"] for r in rows]


# ---------------------------------------------------------------------------
# Prompt-side formatting (the "stats in" text the model receives)
# ---------------------------------------------------------------------------

def _fmt_team_box(box: dict) -> str:
    if not box:
        return "n/a"
    return (
        f"{box.get('pts')} pts on {box.get('fgm')}/{box.get('fga')} FG "
        f"({_pct(box.get('fg_pct'))}), {box.get('fg3m')}/{box.get('fg3a')} 3P "
        f"({_pct(box.get('fg3_pct'))}), {box.get('reb')} reb, {box.get('ast')} ast, "
        f"{box.get('tov')} TO"
    )


def _pct(x) -> str:
    return f"{round((x or 0) * 100):.0f}%"


def format_game_stats(facts: dict) -> str:
    """Render game facts as a compact stat sheet for the model prompt."""
    lines = [
        f"Game: {facts['matchup']} ({facts['date']})",
        f"Final: {facts['final_score']}",
        f"{facts['home']['abbr']} (home): {_fmt_team_box(facts['home']['box'])}",
        f"{facts['away']['abbr']} (away): {_fmt_team_box(facts['away']['box'])}",
        "Top performers:",
    ]
    for p in facts["players"][:6]:
        lines.append(
            f"  - {p['player_name']} ({p['team_abbr']}): {p['pts']} pts, "
            f"{p['reb']} reb, {p['ast']} ast, {p['fgm']}/{p['fga']} FG, "
            f"{p['fg3m']}/{p['fg3a']} 3P, {p['stl']} stl, {p['blk']} blk, {p['tov']} TO"
        )
    return "\n".join(lines)


def format_player_compare_stats(a: dict, b: dict) -> str:
    def line(p: dict) -> str:
        return (
            f"{p['player']} ({p['team']}, {p['games']} g): {p['ppg']} ppg, {p['rpg']} rpg, "
            f"{p['apg']} apg, {p['spg']} spg, {p['bpg']} bpg, {_pct(p['fg_pct'])} FG, "
            f"{_pct(p['fg3_pct'])} 3P, {_pct(p['ft_pct'])} FT, {p['topg']} TO"
        )

    return f"Player A: {line(a)}\nPlayer B: {line(b)}"
