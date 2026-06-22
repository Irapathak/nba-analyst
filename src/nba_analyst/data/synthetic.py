"""Generate a realistic synthetic NBA dataset into SQLite.

Why: stats.nba.com is rate-limited and often unreachable from CI/sandboxes.
This produces internally-consistent box scores (team totals == sum of player
rows) so the eval suite's *factual accuracy* checks are meaningful even on
synthetic data. Use real ingestion (`ingest.py`) for production training data.
"""

from __future__ import annotations

import random
from datetime import date, timedelta

from . import db

TEAMS = [
    (1610612747, "LAL", "Los Angeles Lakers", "Lakers", "Los Angeles"),
    (1610612744, "GSW", "Golden State Warriors", "Warriors", "Golden State"),
    (1610612738, "BOS", "Boston Celtics", "Celtics", "Boston"),
    (1610612749, "MIL", "Milwaukee Bucks", "Bucks", "Milwaukee"),
    (1610612743, "DEN", "Denver Nuggets", "Nuggets", "Denver"),
    (1610612760, "OKC", "Oklahoma City Thunder", "Thunder", "Oklahoma City"),
    (1610612752, "NYK", "New York Knicks", "Knicks", "New York"),
    (1610612755, "PHI", "Philadelphia 76ers", "76ers", "Philadelphia"),
]

FIRST = ["Marcus", "Jalen", "Tyrese", "Devin", "Anthony", "Jayson", "Luka", "Shai",
         "Damian", "Kawhi", "Jimmy", "Bam", "Trae", "Domantas", "Paolo", "Cade"]
LAST = ["Johnson", "Williams", "Brown", "Davis", "Booker", "Tatum", "Doncic", "Edwards",
        "Lillard", "Leonard", "Butler", "Adebayo", "Young", "Sabonis", "Banchero", "Cunningham"]


def _rand_player_line(rng: random.Random, role: str) -> dict:
    """Generate a believable stat line by player role (star/starter/bench)."""
    if role == "star":
        fga = rng.randint(14, 24)
    elif role == "starter":
        fga = rng.randint(6, 13)
    else:
        fga = rng.randint(1, 7)

    fgm = round(fga * rng.uniform(0.38, 0.52))
    fg3a = rng.randint(0, max(1, fga // 2))
    fg3m = min(fgm, rng.randint(0, fg3a))
    ftm = rng.randint(0, 8 if role == "star" else 4)
    fta = ftm + rng.randint(0, 3)
    pts = 2 * (fgm - fg3m) + 3 * fg3m + ftm  # internally consistent points

    reb_cap = 11 if role == "star" else (8 if role == "starter" else 5)
    reb = rng.randint(0, reb_cap)
    oreb = rng.randint(0, min(4, reb))
    ast_cap = 10 if role == "star" else (6 if role == "starter" else 3)
    return {
        "min": round(rng.uniform(8, 38), 1),
        "pts": pts,
        "fgm": fgm, "fga": fga, "fg_pct": round(fgm / fga, 3) if fga else 0.0,
        "fg3m": fg3m, "fg3a": fg3a, "fg3_pct": round(fg3m / fg3a, 3) if fg3a else 0.0,
        "ftm": ftm, "fta": fta, "ft_pct": round(ftm / fta, 3) if fta else 0.0,
        "oreb": oreb, "dreb": reb - oreb, "reb": reb,
        "ast": rng.randint(0, ast_cap), "stl": rng.randint(0, 3), "blk": rng.randint(0, 3),
        "tov": rng.randint(0, 4), "pf": rng.randint(0, 5),
        "plus_minus": rng.randint(-22, 22),
    }


def _team_totals(player_rows: list[dict]) -> dict:
    keys = ["pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb",
            "ast", "stl", "blk", "tov", "pf"]
    totals = {k: sum(p[k] for p in player_rows) for k in keys}
    totals["fg_pct"] = round(totals["fgm"] / totals["fga"], 3) if totals["fga"] else 0.0
    totals["fg3_pct"] = round(totals["fg3m"] / totals["fg3a"], 3) if totals["fg3a"] else 0.0
    totals["ft_pct"] = round(totals["ftm"] / totals["fta"], 3) if totals["fta"] else 0.0
    return totals


def generate(n_games: int = 60, season: str = "2023-24", seed: int = 7) -> None:
    rng = random.Random(seed)
    db.init_db()

    with db.connect() as conn:
        db.upsert(
            conn,
            "teams",
            [
                {"team_id": t[0], "abbreviation": t[1], "full_name": t[2],
                 "nickname": t[3], "city": t[4]}
                for t in TEAMS
            ],
        )

        # Build a stable 10-man roster per team.
        rosters: dict[int, list[tuple[int, str]]] = {}
        pid = 2000
        all_players = []
        for t in TEAMS:
            roster = []
            for _ in range(10):
                name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
                roster.append((pid, name))
                all_players.append({"player_id": pid, "full_name": name, "is_active": 1})
                pid += 1
            rosters[t[0]] = roster
        db.upsert(conn, "players", all_players)

        start = date(2023, 10, 24)
        for g in range(n_games):
            home, away = rng.sample(TEAMS, 2)
            gid = f"00{22300000 + g}"
            game_date = (start + timedelta(days=g // 4)).isoformat()

            home_players = _make_team(conn, rng, gid, home, rosters[home[0]], is_home=1)
            away_players = _make_team(conn, rng, gid, away, rosters[away[0]], is_home=0)

            home_tot = _team_totals(home_players)
            away_tot = _team_totals(away_players)

            db.upsert(conn, "games", [{
                "game_id": gid, "season": season, "game_date": game_date,
                "home_team_id": home[0], "away_team_id": away[0],
                "home_team_abbr": home[1], "away_team_abbr": away[1],
                "home_pts": home_tot["pts"], "away_pts": away_tot["pts"],
                "winner_team_id": home[0] if home_tot["pts"] > away_tot["pts"] else away[0],
                "matchup": f"{home[1]} vs. {away[1]}",
            }])

            for tid, abbr, is_home, tot in [
                (home[0], home[1], 1, home_tot), (away[0], away[1], 0, away_tot)
            ]:
                db.upsert(conn, "team_box", [{
                    "game_id": gid, "team_id": tid, "team_abbr": abbr, "is_home": is_home, **tot
                }])


def _make_team(conn, rng, gid, team, roster, is_home) -> list[dict]:
    roles = ["star", "star", "starter", "starter", "starter", "bench", "bench", "bench", "bench", "bench"]
    rows = []
    for (player_id, player_name), role in zip(roster, roles, strict=True):
        line = _rand_player_line(rng, role)
        row = {
            "game_id": gid, "team_id": team[0], "team_abbr": team[1],
            "player_id": player_id, "player_name": player_name,
            "start_pos": "G" if role != "bench" else None,
            **line,
        }
        rows.append(row)
    db.upsert(conn, "player_box", rows)
    return rows
