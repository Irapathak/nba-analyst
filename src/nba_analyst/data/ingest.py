"""Ingest NBA data via `nba_api` (stats.nba.com) into SQLite.

stats.nba.com is unofficial and rate-limited, so every call is wrapped with
exponential backoff and a polite inter-request delay. If you cannot reach the
API (CI, offline, sandbox), use `nba_analyst.data.synthetic` to populate a
realistic DB instead.

Example:
    python -m nba_analyst.cli ingest --season 2023-24 --max-games 50
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from rich.console import Console
from tenacity import retry, stop_after_attempt, wait_exponential

from . import db

console = Console()

REQUEST_DELAY_S = 0.7  # polite delay between stats.nba.com calls


@dataclass
class IngestStats:
    games: int = 0
    team_box: int = 0
    player_box: int = 0
    pbp: int = 0


def _lazy_imports():
    """Import nba_api lazily so the package installs/loads without it present."""
    from nba_api.stats.endpoints import (  # noqa: PLC0415
        boxscoretraditionalv2,
        leaguegamefinder,
        playbyplayv2,
    )
    from nba_api.stats.static import players as static_players  # noqa: PLC0415
    from nba_api.stats.static import teams as static_teams  # noqa: PLC0415

    return {
        "leaguegamefinder": leaguegamefinder,
        "boxscoretraditionalv2": boxscoretraditionalv2,
        "playbyplayv2": playbyplayv2,
        "static_players": static_players,
        "static_teams": static_teams,
    }


@retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=1, min=2, max=30))
def _call(fn, **kwargs):
    time.sleep(REQUEST_DELAY_S)
    return fn(**kwargs)


def load_static_reference(conn) -> None:
    api = _lazy_imports()
    teams = api["static_teams"].get_teams()
    db.upsert(
        conn,
        "teams",
        [
            {
                "team_id": t["id"],
                "abbreviation": t["abbreviation"],
                "full_name": t["full_name"],
                "nickname": t["nickname"],
                "city": t["city"],
            }
            for t in teams
        ],
    )
    players = api["static_players"].get_players()
    db.upsert(
        conn,
        "players",
        [
            {"player_id": p["id"], "full_name": p["full_name"], "is_active": int(p["is_active"])}
            for p in players
        ],
    )


def _safe(row: dict, key: str):
    val = row.get(key)
    return None if val == "" else val


def ingest_season(season: str, max_games: int | None = None) -> IngestStats:
    """Fetch a season's games + box scores + play-by-play into the DB.

    `season` is the NBA format, e.g. "2023-24".
    """
    api = _lazy_imports()
    stats = IngestStats()
    db.init_db()

    with db.connect() as conn:
        load_static_reference(conn)

        finder = _call(
            api["leaguegamefinder"].LeagueGameFinder,
            season_nullable=season,
            league_id_nullable="00",
        )
        games_df = finder.get_data_frames()[0]

        # LeagueGameFinder returns one row per team per game; collapse to unique games.
        game_ids = list(dict.fromkeys(games_df["GAME_ID"].tolist()))
        if max_games:
            game_ids = game_ids[:max_games]

        console.print(f"[bold]Ingesting {len(game_ids)} games for {season}[/bold]")

        for i, gid in enumerate(game_ids, 1):
            try:
                stats = _ingest_one_game(conn, api, season, gid, games_df, stats)
            except Exception as exc:  # noqa: BLE001 - keep going on per-game failures
                console.print(f"[yellow]skip {gid}: {exc}[/yellow]")
            if i % 10 == 0:
                console.print(f"  …{i}/{len(game_ids)}")

    console.print(f"[green]Done[/green] {stats}")
    return stats


def _ingest_one_game(conn, api, season, gid, games_df, stats: IngestStats) -> IngestStats:
    rows = games_df[games_df["GAME_ID"] == gid]
    home_row = rows[rows["MATCHUP"].str.contains("vs.", na=False)]
    away_row = rows[rows["MATCHUP"].str.contains("@", na=False)]
    if home_row.empty or away_row.empty:
        return stats
    home = home_row.iloc[0]
    away = away_row.iloc[0]

    home_pts = int(home["PTS"])
    away_pts = int(away["PTS"])
    db.upsert(
        conn,
        "games",
        [
            {
                "game_id": gid,
                "season": season,
                "game_date": str(home["GAME_DATE"]),
                "home_team_id": int(home["TEAM_ID"]),
                "away_team_id": int(away["TEAM_ID"]),
                "home_team_abbr": home["TEAM_ABBREVIATION"],
                "away_team_abbr": away["TEAM_ABBREVIATION"],
                "home_pts": home_pts,
                "away_pts": away_pts,
                "winner_team_id": int(home["TEAM_ID"]) if home_pts > away_pts else int(away["TEAM_ID"]),
                "matchup": home["MATCHUP"],
            }
        ],
    )
    stats.games += 1

    box = _call(api["boxscoretraditionalv2"].BoxScoreTraditionalV2, game_id=gid)
    frames = box.get_normalized_dict()

    player_rows = []
    for p in frames.get("PlayerStats", []):
        player_rows.append(
            {
                "game_id": gid,
                "team_id": p.get("TEAM_ID"),
                "team_abbr": p.get("TEAM_ABBREVIATION"),
                "player_id": p.get("PLAYER_ID"),
                "player_name": p.get("PLAYER_NAME"),
                "start_pos": _safe(p, "START_POSITION"),
                "min": _parse_minutes(p.get("MIN")),
                "pts": _safe(p, "PTS"),
                "fgm": _safe(p, "FGM"), "fga": _safe(p, "FGA"), "fg_pct": _safe(p, "FG_PCT"),
                "fg3m": _safe(p, "FG3M"), "fg3a": _safe(p, "FG3A"), "fg3_pct": _safe(p, "FG3_PCT"),
                "ftm": _safe(p, "FTM"), "fta": _safe(p, "FTA"), "ft_pct": _safe(p, "FT_PCT"),
                "oreb": _safe(p, "OREB"), "dreb": _safe(p, "DREB"), "reb": _safe(p, "REB"),
                "ast": _safe(p, "AST"), "stl": _safe(p, "STL"), "blk": _safe(p, "BLK"),
                "tov": _safe(p, "TO"), "pf": _safe(p, "PF"),
                "plus_minus": _safe(p, "PLUS_MINUS"),
            }
        )
    stats.player_box += db.upsert(conn, "player_box", player_rows)

    team_rows = []
    for t in frames.get("TeamStats", []):
        is_home = int(t.get("TEAM_ID") == int(home["TEAM_ID"]))
        team_rows.append(
            {
                "game_id": gid,
                "team_id": t.get("TEAM_ID"),
                "team_abbr": t.get("TEAM_ABBREVIATION"),
                "is_home": is_home,
                "pts": _safe(t, "PTS"),
                "fgm": _safe(t, "FGM"), "fga": _safe(t, "FGA"), "fg_pct": _safe(t, "FG_PCT"),
                "fg3m": _safe(t, "FG3M"), "fg3a": _safe(t, "FG3A"), "fg3_pct": _safe(t, "FG3_PCT"),
                "ftm": _safe(t, "FTM"), "fta": _safe(t, "FTA"), "ft_pct": _safe(t, "FT_PCT"),
                "oreb": _safe(t, "OREB"), "dreb": _safe(t, "DREB"), "reb": _safe(t, "REB"),
                "ast": _safe(t, "AST"), "stl": _safe(t, "STL"), "blk": _safe(t, "BLK"),
                "tov": _safe(t, "TO"), "pf": _safe(t, "PF"),
            }
        )
    stats.team_box += db.upsert(conn, "team_box", team_rows)

    try:
        pbp = _call(api["playbyplayv2"].PlayByPlayV2, game_id=gid)
        pbp_rows = []
        for e in pbp.get_normalized_dict().get("PlayByPlay", []):
            desc = e.get("HOMEDESCRIPTION") or e.get("VISITORDESCRIPTION") or e.get("NEUTRALDESCRIPTION")
            pbp_rows.append(
                {
                    "game_id": gid,
                    "event_num": e.get("EVENTNUM"),
                    "period": e.get("PERIOD"),
                    "clock": e.get("PCTIMESTRING"),
                    "home_score": _score_part(e.get("SCORE"), 1),
                    "away_score": _score_part(e.get("SCORE"), 0),
                    "description": desc,
                }
            )
        stats.pbp += db.upsert(conn, "play_by_play", pbp_rows)
    except Exception:  # noqa: BLE001 - pbp is optional/best-effort
        pass

    return stats


def _parse_minutes(val) -> float | None:
    if not val:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    # nba_api sometimes returns "MM:SS" or "MM.000000:SS"
    try:
        if ":" in str(val):
            mm, ss = str(val).split(":")
            return round(float(mm) + float(ss) / 60.0, 2)
        return float(val)
    except (ValueError, TypeError):
        return None


def _score_part(score, idx):
    if not score or "-" not in str(score):
        return None
    try:
        return int(str(score).split("-")[idx].strip())
    except (ValueError, IndexError):
        return None
