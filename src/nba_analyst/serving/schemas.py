"""Pydantic request/response models for the serving API."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, model_validator


class Task(str, Enum):
    game_analysis = "game_analysis"
    predictive_commentary = "predictive_commentary"
    player_comparison = "player_comparison"


class AnalyzeRequest(BaseModel):
    task: Task = Task.game_analysis
    game_id: str | None = Field(default=None, description="NBA game id (for game tasks)")
    player: str | None = Field(default=None, description="Player full name (player tasks)")
    player_b: str | None = Field(default=None, description="Second player (comparison task)")
    max_new_tokens: int | None = Field(default=None, ge=16, le=1024)

    @model_validator(mode="after")
    def _check_inputs(self):
        if self.task == Task.player_comparison:
            if not (self.player and self.player_b):
                raise ValueError("player_comparison requires both `player` and `player_b`")
        else:
            if not self.game_id:
                raise ValueError(f"{self.task.value} requires `game_id`")
        return self


class AnalyzeResponse(BaseModel):
    task: Task
    analysis: str
    stat_sheet: str
    model: str
    backend: str
    latency_ms: float
    request_id: str


class HealthResponse(BaseModel):
    status: str
    backend: str
    model: str
    db_games: int


class GameSummary(BaseModel):
    game_id: str
    matchup: str
    date: str
    final_score: str
