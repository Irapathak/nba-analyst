"""Layer 3: eval metrics behave sensibly on grounded vs hallucinated text."""

from __future__ import annotations

from nba_analyst.eval import metrics as M

FACTS = {
    "winner": "BOS",
    "loser": "LAL",
    "home_abbr": "BOS",
    "away_abbr": "LAL",
    "home_pts": 112,
    "away_pts": 104,
    "margin": 8,
    "top_scorer": {"player": "Jayson Tatum", "team": "BOS", "value": 30},
    "valid_players": ["Jayson Tatum", "Anthony Davis"],
    "numbers": [8, 30, 104, 112],
}

GROUNDED = (
    "BOS defeated LAL 112-104, an 8-point win. Jayson Tatum led the way with 30 points."
)
HALLUCINATED = (
    "LAL beat BOS 150-90 in a blowout. Some Random Player exploded for 75 points "
    "and 60 rebounds."
)


def test_grounded_scores_better_than_hallucinated():
    g = M.evaluate_example(GROUNDED, GROUNDED, FACTS)
    h = M.evaluate_example(HALLUCINATED, GROUNDED, FACTS)
    assert g.factual_accuracy > h.factual_accuracy
    assert g.hallucination_rate < h.hallucination_rate
    assert g.number_grounding > h.number_grounding


def test_winner_and_score_checks():
    g = M.evaluate_example(GROUNDED, GROUNDED, FACTS)
    assert g.winner_correct == 1.0
    assert g.score_correct == 1.0
    assert g.top_scorer_mentioned == 1.0


def test_fabricated_name_detected():
    fab = M.fabricated_names("Some Random Player scored a lot.", FACTS["valid_players"])
    assert "Some Random" in fab or any("Random" in f for f in fab)


def test_rouge_l_self_is_high():
    assert M.rouge_l(GROUNDED, GROUNDED) > 0.9
