"""SQLite schema + thin helpers for the NBA data warehouse.

Tables are intentionally denormalized-ish and stat-rich so the dataset builder
can assemble "stats in -> analysis out" pairs without complex joins.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

from ..config import settings

SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS teams (
    team_id       INTEGER PRIMARY KEY,
    abbreviation  TEXT,
    full_name     TEXT,
    nickname      TEXT,
    city          TEXT
);

CREATE TABLE IF NOT EXISTS players (
    player_id   INTEGER PRIMARY KEY,
    full_name   TEXT,
    is_active    INTEGER DEFAULT 1
);

CREATE TABLE IF NOT EXISTS games (
    game_id        TEXT PRIMARY KEY,
    season         TEXT,
    game_date      TEXT,
    home_team_id   INTEGER,
    away_team_id   INTEGER,
    home_team_abbr TEXT,
    away_team_abbr TEXT,
    home_pts       INTEGER,
    away_pts       INTEGER,
    winner_team_id INTEGER,
    matchup        TEXT,
    FOREIGN KEY (home_team_id) REFERENCES teams(team_id),
    FOREIGN KEY (away_team_id) REFERENCES teams(team_id)
);

CREATE TABLE IF NOT EXISTS team_box (
    game_id     TEXT,
    team_id     INTEGER,
    team_abbr   TEXT,
    is_home     INTEGER,
    pts         INTEGER,
    fgm         INTEGER, fga INTEGER, fg_pct REAL,
    fg3m        INTEGER, fg3a INTEGER, fg3_pct REAL,
    ftm         INTEGER, fta INTEGER, ft_pct REAL,
    oreb        INTEGER, dreb INTEGER, reb INTEGER,
    ast         INTEGER, stl INTEGER, blk INTEGER,
    tov         INTEGER, pf  INTEGER,
    PRIMARY KEY (game_id, team_id),
    FOREIGN KEY (game_id) REFERENCES games(game_id)
);

CREATE TABLE IF NOT EXISTS player_box (
    game_id     TEXT,
    team_id     INTEGER,
    team_abbr   TEXT,
    player_id   INTEGER,
    player_name TEXT,
    start_pos   TEXT,
    min         REAL,
    pts         INTEGER,
    fgm         INTEGER, fga INTEGER, fg_pct REAL,
    fg3m        INTEGER, fg3a INTEGER, fg3_pct REAL,
    ftm         INTEGER, fta INTEGER, ft_pct REAL,
    oreb        INTEGER, dreb INTEGER, reb INTEGER,
    ast         INTEGER, stl INTEGER, blk INTEGER,
    tov         INTEGER, pf  INTEGER,
    plus_minus  REAL,
    PRIMARY KEY (game_id, player_id),
    FOREIGN KEY (game_id) REFERENCES games(game_id)
);

CREATE TABLE IF NOT EXISTS play_by_play (
    game_id        TEXT,
    event_num      INTEGER,
    period         INTEGER,
    clock          TEXT,
    home_score     INTEGER,
    away_score     INTEGER,
    description    TEXT,
    PRIMARY KEY (game_id, event_num),
    FOREIGN KEY (game_id) REFERENCES games(game_id)
);

CREATE INDEX IF NOT EXISTS idx_player_box_player ON player_box(player_id);
CREATE INDEX IF NOT EXISTS idx_player_box_game   ON player_box(game_id);
CREATE INDEX IF NOT EXISTS idx_games_date        ON games(game_date);
"""


def get_db_path() -> Path:
    return settings.db_abspath


@contextmanager
def connect(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    path = Path(db_path) if db_path else get_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)


def upsert(conn: sqlite3.Connection, table: str, rows: Iterable[dict]) -> int:
    """Insert-or-replace a batch of dict rows into `table`. Returns count written."""
    rows = list(rows)
    if not rows:
        return 0
    cols = list(rows[0].keys())
    placeholders = ", ".join("?" for _ in cols)
    collist = ", ".join(cols)
    sql = f"INSERT OR REPLACE INTO {table} ({collist}) VALUES ({placeholders})"
    conn.executemany(sql, [[r.get(c) for c in cols] for r in rows])
    return len(rows)


def count(conn: sqlite3.Connection, table: str) -> int:
    cur = conn.execute(f"SELECT COUNT(*) AS n FROM {table}")
    return int(cur.fetchone()["n"])
