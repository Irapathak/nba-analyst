"""Layer 1/2: training-pair construction."""

from __future__ import annotations

import json

from nba_analyst.config import settings


def _load(name):
    path = settings.dataset_abspath / name
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_splits_exist_and_disjoint():
    train = _load("train.jsonl")
    val = _load("val.jsonl")
    assert train and val
    train_ids = {r["id"] for r in train}
    val_ids = {r["id"] for r in val}
    assert train_ids.isdisjoint(val_ids)


def test_record_schema():
    rec = _load("train.jsonl")[0]
    for key in ("id", "task", "instruction", "input", "output", "facts", "messages"):
        assert key in rec
    roles = [m["role"] for m in rec["messages"]]
    assert roles == ["system", "user", "assistant"]
    assert rec["task"] in {"game_analysis", "predictive_commentary", "player_comparison"}


def test_all_three_tasks_present():
    tasks = {r["task"] for r in _load("train.jsonl") + _load("val.jsonl")}
    assert {"game_analysis", "predictive_commentary", "player_comparison"} <= tasks
