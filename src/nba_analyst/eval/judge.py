"""LLM-as-judge: expert-preference scoring and pairwise base-vs-tuned voting.

Two modes:
  - score_analysis : absolute rubric scores (accuracy/insight/fluency) 1-5.
  - pairwise       : which of two analyses (A/B) an expert prefers, with
                     A/B order randomized per call to cancel position bias.

Requires an OpenAI-compatible endpoint (OPENAI_API_KEY / OPENAI_BASE_URL).
"""

from __future__ import annotations

import json
import random

from .. import clients
from ..config import settings

_RUBRIC_SYSTEM = (
    "You are a strict NBA editorial judge. Score the analysis on three axes from 1-5: "
    "factual_accuracy (consistent with the stat sheet, no invented facts), "
    "insight (non-obvious, analytically useful observations), and "
    "fluency (clear, broadcast-quality prose). "
    "Return ONLY compact JSON: "
    '{"factual_accuracy": int, "insight": int, "fluency": int, "rationale": str}'
)

_PAIRWISE_SYSTEM = (
    "You are a strict NBA editorial judge. Given a stat sheet and two analyses (A and B), "
    "decide which is the better expert analysis, judging accuracy first, then insight, then "
    'fluency. Return ONLY JSON: {"winner": "A"|"B"|"tie", "rationale": str}'
)


def score_analysis(stat_sheet: str, analysis: str, model: str | None = None) -> dict:
    model = model or settings.judge_model
    user = f"STAT SHEET:\n{stat_sheet}\n\nANALYSIS:\n{analysis}"
    raw = clients.chat(
        [{"role": "system", "content": _RUBRIC_SYSTEM}, {"role": "user", "content": user}],
        model=model,
        temperature=0.0,
        max_tokens=300,
        response_format={"type": "json_object"},
    )
    data = _safe_json(raw)
    for k in ("factual_accuracy", "insight", "fluency"):
        data[k] = _clamp(data.get(k))
    data["overall"] = round((data["factual_accuracy"] + data["insight"] + data["fluency"]) / 3, 3)
    return data


def pairwise(
    stat_sheet: str,
    analysis_base: str,
    analysis_tuned: str,
    model: str | None = None,
    rng: random.Random | None = None,
) -> dict:
    """Returns {"preferred": "base"|"tuned"|"tie", "rationale": str}.
    A/B positions are randomized to remove position bias."""
    model = model or settings.judge_model
    rng = rng or random.Random()
    tuned_is_a = rng.random() < 0.5
    a, b = (analysis_tuned, analysis_base) if tuned_is_a else (analysis_base, analysis_tuned)

    user = f"STAT SHEET:\n{stat_sheet}\n\nANALYSIS A:\n{a}\n\nANALYSIS B:\n{b}"
    raw = clients.chat(
        [{"role": "system", "content": _PAIRWISE_SYSTEM}, {"role": "user", "content": user}],
        model=model,
        temperature=0.0,
        max_tokens=200,
        response_format={"type": "json_object"},
    )
    data = _safe_json(raw)
    winner = str(data.get("winner", "tie")).upper()
    if winner == "A":
        preferred = "tuned" if tuned_is_a else "base"
    elif winner == "B":
        preferred = "base" if tuned_is_a else "tuned"
    else:
        preferred = "tie"
    return {"preferred": preferred, "rationale": data.get("rationale", "")}


def _safe_json(raw: str) -> dict:
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        start, end = raw.find("{"), raw.rfind("}")
        if 0 <= start < end:
            try:
                return json.loads(raw[start : end + 1])
            except json.JSONDecodeError:
                pass
    return {}


def _clamp(v) -> int:
    try:
        return max(1, min(5, int(round(float(v)))))
    except (TypeError, ValueError):
        return 1
