"""Layer 1: data integrity + fact extraction."""

from __future__ import annotations

from nba_analyst.data import db
from nba_analyst.data import facts as F


def test_team_points_equal_sum_of_players():
    """Synthetic box scores must be internally consistent for factual evals."""
    with db.connect() as conn:
        for gid in F.list_game_ids(conn):
            gf = F.game_facts(conn, gid)
            for side in ("home", "away"):
                abbr = gf[side]["abbr"]
                player_pts = sum(
                    p["pts"] for p in gf["players"] if p["team_abbr"] == abbr
                )
                assert gf[side]["pts"] == player_pts


def test_winner_matches_score():
    with db.connect() as conn:
        gid = F.list_game_ids(conn, 1)[0]
        gf = F.game_facts(conn, gid)
        hi = max(gf["home"]["pts"], gf["away"]["pts"])
        assert str(hi) in gf["final_score"]
        assert gf["winner"] in (gf["home"]["abbr"], gf["away"]["abbr"])
        assert gf["winner"] != gf["loser"]


def test_player_season_facts():
    with db.connect() as conn:
        name = F.all_player_names(conn, min_games=2)[0]
        pf = F.player_season_facts(conn, name)
        assert pf["games"] >= 2
        assert pf["ppg"] >= 0
        assert 0.0 <= pf["fg_pct"] <= 1.0


def test_format_game_stats_contains_final():
    with db.connect() as conn:
        gf = F.game_facts(conn, F.list_game_ids(conn, 1)[0])
        sheet = F.format_game_stats(gf)
        assert "Final:" in sheet
        assert gf["winner"] in sheet
