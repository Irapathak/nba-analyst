"""Shared fixtures: an isolated synthetic DB + dataset for the test session."""

from __future__ import annotations

import pytest

from nba_analyst.config import settings


@pytest.fixture(scope="session", autouse=True)
def synthetic_db(tmp_path_factory):
    """Point the app at a temp DB seeded with synthetic data + a built dataset."""
    tmp = tmp_path_factory.mktemp("nba")
    settings.db_path = tmp / "nba.sqlite"
    settings.dataset_dir = tmp / "datasets"
    settings.backend = "stub"

    from nba_analyst.data import build_dataset, synthetic

    synthetic.generate(n_games=24, seed=99)
    build_dataset.build(use_teacher=False, val_frac=0.25)
    yield
