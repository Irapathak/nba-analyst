"""Deterministic, fact-grounded analysis generators.

These produce the "expert analysis out" side of training pairs when no teacher
LLM is configured. They are intentionally varied and grounded strictly in the
numbers from `facts.py`, so targets never hallucinate. For higher-quality
targets, use `teacher.py` (LLM distillation) which is also grounded in the same
stat sheet.
"""

from __future__ import annotations

import random

SYSTEM_PROMPT = (
    "You are an expert NBA analyst. Write sharp, accurate, broadcast-quality "
    "analysis grounded strictly in the provided statistics. Never invent numbers, "
    "players, or events that are not supported by the stat sheet."
)

INSTRUCTIONS = {
    "game_analysis": "Write an expert game recap and analysis based on these stats.",
    "player_comparison": "Compare these two players and argue who had the stronger stretch.",
    "predictive_commentary": "Give forward-looking analyst commentary and a prediction for the team's next game.",
}


def _pct(x) -> str:
    return f"{round((x or 0) * 100)}%"


def game_analysis_target(facts: dict, rng: random.Random | None = None) -> str:
    rng = rng or random.Random(hash(facts["game_id"]) & 0xFFFF)
    w, margin = facts["winner"], facts["margin"]
    ts = facts["top_scorer"]
    reb = facts["top_rebounder"]
    ast = facts["top_assist"]

    if margin <= 5:
        framing = rng.choice(
            [
                f"In a nail-biter that came down to the wire, {w} held on",
                f"{w} survived a back-and-forth battle",
                f"It took everything they had, but {w} edged it out",
            ]
        )
    elif margin <= 14:
        framing = rng.choice(
            [
                f"{w} controlled the margins to take a solid win",
                f"{w} pulled away in the second half",
                f"{w} built a comfortable cushion en route to victory",
            ]
        )
    else:
        framing = rng.choice(
            [
                f"{w} delivered a statement blowout",
                f"{w} dominated from the opening tip",
                f"It was never close — {w} ran away with it",
            ]
        )

    parts = [
        f"{framing}, {facts['final_score']}.",
        (
            f"{ts['player']} led all scorers with {ts['value']} points"
            if ts
            else ""
        ),
    ]
    if reb and reb["value"]:
        parts.append(f", while {reb['player']} controlled the glass with {reb['value']} rebounds")
    if ast and ast["value"]:
        parts.append(f" and {ast['player']} orchestrated the offense with {ast['value']} assists")
    parts.append(".")

    home, away = facts["home"], facts["away"]
    hb, ab = home["box"], away["box"]
    if hb and ab:
        parts.append(
            f" The {home['abbr']} shot {_pct(hb.get('fg_pct'))} from the field "
            f"({_pct(hb.get('fg3_pct'))} from three) compared to {_pct(ab.get('fg_pct'))} "
            f"for the {away['abbr']}."
        )
        diff_tov = (ab.get("tov") or 0) - (hb.get("tov") or 0)
        if abs(diff_tov) >= 3:
            cleaner = home["abbr"] if diff_tov > 0 else away["abbr"]
            parts.append(f" Ball security was decisive — {cleaner} won the turnover battle.")

    return "".join(p for p in parts if p).strip()


def player_comparison_target(a: dict, b: dict, rng: random.Random | None = None) -> str:
    rng = rng or random.Random((hash(a["player"]) ^ hash(b["player"])) & 0xFFFF)

    def score(p):
        return p["ppg"] + 1.2 * p["apg"] + 1.0 * p["rpg"] + 2 * p["spg"] + 2 * p["bpg"] - p["topg"]

    better = a if score(a) >= score(b) else b
    other = b if better is a else a

    return (
        f"Both players bring real value, but {better['player']} has the edge over this stretch. "
        f"{better['player']} is averaging {better['ppg']} points, {better['rpg']} rebounds, and "
        f"{better['apg']} assists on {_pct(better['fg_pct'])} shooting, versus {other['ppg']}/"
        f"{other['rpg']}/{other['apg']} on {_pct(other['fg_pct'])} for {other['player']}. "
        f"{better['player']}'s superior all-around production — and efficiency — makes the difference, "
        f"though {other['player']} remains a high-impact contributor."
    )


def predictive_commentary_target(facts: dict, rng: random.Random | None = None) -> str:
    rng = rng or random.Random(hash(facts["game_id"]) & 0xFFFF)
    w, margin = facts["winner"], facts["margin"]
    ts = facts["top_scorer"]
    confidence = "strong" if margin >= 12 else "cautious"
    return (
        f"Coming off this {('decisive' if margin >= 12 else 'hard-fought')} result, {w} carries real "
        f"momentum forward. With {ts['player']} producing at a {ts['value']}-point clip, the offense "
        f"has a clear go-to option. Expect a {confidence} outlook for their next outing: if they "
        f"sustain this shooting efficiency and limit turnovers, they should remain favored, though "
        f"opponents will key in on {ts['player']} and force secondary scorers to step up."
    )
