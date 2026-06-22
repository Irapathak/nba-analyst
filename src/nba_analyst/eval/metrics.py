"""Objective, reference-based eval metrics.

These do NOT require an LLM. They compare generated analysis against the
structured ground-truth `facts` captured during dataset construction:

  - factual_accuracy : fraction of checkable claims that are correct
      (winner named correctly, final score correct, top scorer mentioned)
  - number_grounding : fraction of numbers in the text that match real stats
  - hallucination_rate : 1 - grounding, plus fabricated player names
  - rouge_l : surface overlap with the reference target (style proxy)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Numbers we don't penalize as "ungrounded" (common words / small counts / years).
_SAFE_NUMBERS = set(range(0, 5)) | {2023, 2024, 2025}
_NUM_RE = re.compile(r"\b\d{1,4}\b")
_NAME_RE = re.compile(r"\b([A-Z][a-z]+ [A-Z][a-z]+(?:'[a-z]+)?)\b")

# TitleCase bigrams that are not player names (avoid false hallucination flags).
_NAME_STOPLIST = {
    "Final Score", "Top Performers", "Stat Sheet", "Player A", "Player B",
    "New York", "Los Angeles", "Golden State", "Oklahoma City",
}


@dataclass
class ExampleMetrics:
    factual_accuracy: float
    number_grounding: float
    hallucination_rate: float
    rouge_l: float
    winner_correct: float
    score_correct: float
    top_scorer_mentioned: float
    checks: int


def _numbers(text: str) -> list[int]:
    return [int(x) for x in _NUM_RE.findall(text)]


def number_grounding(text: str, valid_numbers: set[int]) -> float:
    nums = [n for n in _numbers(text) if n not in _SAFE_NUMBERS]
    if not nums:
        return 1.0
    grounded = sum(1 for n in nums if n in valid_numbers)
    return grounded / len(nums)


def fabricated_names(text: str, valid_players: list[str]) -> list[str]:
    valid_tokens = set()
    for name in valid_players:
        valid_tokens.add(name)
    found = {m.group(1) for m in _NAME_RE.finditer(text)}
    fabricated = []
    for name in found:
        if name in _NAME_STOPLIST:
            continue
        # Count as fabricated only if neither the full name nor its surname
        # matches any valid player (surname match tolerates "Tatum" vs full name).
        surname = name.split()[-1]
        if name in valid_players:
            continue
        if any(surname == vp.split()[-1] for vp in valid_players):
            continue
        fabricated.append(name)
    return fabricated


def factual_checks(text: str, facts: dict) -> dict:
    """Return per-claim correctness for game-style facts. Player-compare facts
    have no objective winner/score, so only grounding/name checks apply."""
    checks: dict[str, float] = {}
    t = text.lower()

    if "winner" in facts and facts.get("winner"):
        winner = facts["winner"].lower()
        loser = facts.get("loser", "").lower()
        # Correct if the winner is named and the loser is NOT the subject of a
        # win verb. Verb must directly follow the loser (within ~2 tokens) and we
        # avoid the noun "win" (as in "8-point win") to prevent false positives.
        winner_mentioned = winner in t
        win_verbs = r"(won|beat|beats|defeated|defeats|topped|tops|edged|outlasted|outscored)"
        loser_claimed_winner = bool(
            re.search(rf"\b{re.escape(loser)}\b(?:\s+\w+){{0,2}}\s+{win_verbs}\b", t)
        ) if loser else False
        checks["winner_correct"] = float(winner_mentioned and not loser_claimed_winner)

    if facts.get("home_pts") is not None and facts.get("away_pts") is not None:
        wanted = {int(facts["home_pts"]), int(facts["away_pts"])}
        nums = set(_numbers(text))
        checks["score_correct"] = float(wanted.issubset(nums))

    ts = facts.get("top_scorer")
    if ts and ts.get("player"):
        surname = ts["player"].split()[-1].lower()
        checks["top_scorer_mentioned"] = float(surname in t)

    return checks


def rouge_l(prediction: str, reference: str) -> float:
    try:
        from rouge_score import rouge_scorer  # local import (eval extra)

        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        return scorer.score(reference, prediction)["rougeL"].fmeasure
    except ImportError:
        return _rouge_l_fallback(prediction, reference)


def _rouge_l_fallback(prediction: str, reference: str) -> float:
    """LCS-based ROUGE-L F1 if rouge_score isn't installed."""
    a = prediction.split()
    b = reference.split()
    if not a or not b:
        return 0.0
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if a[i - 1] == b[j - 1] else max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[-1][-1]
    prec, rec = lcs / len(a), lcs / len(b)
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


def evaluate_example(prediction: str, reference: str, facts: dict) -> ExampleMetrics:
    valid_numbers = set(facts.get("numbers", []))
    # Player-comparison facts store averages in player_a/player_b; allow those too.
    for key in ("player_a", "player_b"):
        p = facts.get(key)
        if isinstance(p, dict):
            valid_numbers |= {int(round(v)) for v in p.values() if isinstance(v, (int, float))}

    grounding = number_grounding(prediction, valid_numbers)
    fab = fabricated_names(prediction, facts.get("valid_players", []))
    name_penalty = min(len(fab) * 0.34, 1.0)
    hallucination = max(0.0, min(1.0, (1.0 - grounding) * 0.7 + name_penalty * 0.3))

    checks = factual_checks(prediction, facts)
    factual = sum(checks.values()) / len(checks) if checks else float(grounding > 0.8)

    return ExampleMetrics(
        factual_accuracy=round(factual, 4),
        number_grounding=round(grounding, 4),
        hallucination_rate=round(hallucination, 4),
        rouge_l=round(rouge_l(prediction, reference), 4),
        winner_correct=checks.get("winner_correct", float("nan")),
        score_correct=checks.get("score_correct", float("nan")),
        top_scorer_mentioned=checks.get("top_scorer_mentioned", float("nan")),
        checks=len(checks),
    )
