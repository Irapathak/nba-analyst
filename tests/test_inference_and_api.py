"""Layer 2/4: stub inference + FastAPI endpoints (auth, analyze, metrics)."""

from __future__ import annotations

import pytest

from nba_analyst.config import settings
from nba_analyst.data import db
from nba_analyst.data import facts as F
from nba_analyst.inference import ModelClient
from nba_analyst.training.prompts import build_messages


def _sheet():
    with db.connect() as conn:
        gf = F.game_facts(conn, F.list_game_ids(conn, 1)[0])
        return F.format_game_stats(gf), gf


def test_stub_tuned_is_grounded_and_differs_from_base():
    sheet, gf = _sheet()
    msgs = build_messages("Recap this game.", sheet)
    base = ModelClient(style="base").generate(msgs).text
    tuned = ModelClient(style="tuned").generate(msgs).text
    assert base != tuned
    assert gf["winner"] in tuned  # tuned names the actual winner


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    from nba_analyst.serving.api import app

    settings.api_keys = "test-key"
    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_analyze_requires_key(client):
    with db.connect() as conn:
        gid = F.list_game_ids(conn, 1)[0]
    assert client.post("/analyze", json={"task": "game_analysis", "game_id": gid}).status_code == 401


def test_analyze_ok(client):
    with db.connect() as conn:
        gid = F.list_game_ids(conn, 1)[0]
    r = client.post(
        "/analyze",
        headers={"X-API-Key": "test-key"},
        json={"task": "game_analysis", "game_id": gid},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["analysis"]
    assert body["latency_ms"] >= 0
    assert "Final:" in body["stat_sheet"]


def test_analyze_validation_error(client):
    # player_comparison without players -> 422 from pydantic validation
    r = client.post(
        "/analyze", headers={"X-API-Key": "test-key"}, json={"task": "player_comparison"}
    )
    assert r.status_code == 422


def test_metrics_endpoint(client):
    assert "nba_analyst_requests_total" in client.get("/metrics").text
