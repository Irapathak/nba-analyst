"""FastAPI app: auth, rate limiting, request logging, Prometheus + p95 metrics.

Endpoints:
  GET  /health        - liveness + backend/model + DB game count
  GET  /games         - sample of available game_ids (handy for the demo)
  GET  /players       - sample of available player names
  POST /analyze       - main inference endpoint (auth + rate limited)
  GET  /stats         - rolling p50/p95/p99 latency (human-friendly)
  GET  /metrics       - Prometheus exposition format
"""

from __future__ import annotations

import logging
import time
import uuid

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from ..config import settings
from . import service
from .auth import require_api_key
from .metrics import INFLIGHT, LATENCY, REQUESTS, rolling
from .schemas import AnalyzeRequest, AnalyzeResponse, GameSummary, HealthResponse

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(name)s %(message)s',
)
logger = logging.getLogger("nba_analyst.api")


def _rate_limit_key(request: Request) -> str:
    # Rate limit per API key when present, else per client IP.
    return request.headers.get("x-api-key") or get_remote_address(request)


limiter = Limiter(key_func=_rate_limit_key, default_limits=[])

app = FastAPI(
    title="NBA Analyst LLM",
    version="0.1.0",
    description="Expert NBA game analysis, player comparisons, and predictive commentary.",
)
app.state.limiter = limiter

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RateLimitExceeded)
async def _rate_limit_handler(request: Request, exc: RateLimitExceeded):
    REQUESTS.labels(task="analyze", status="rate_limited").inc()
    return JSONResponse(status_code=429, content={"detail": f"Rate limit exceeded: {exc.detail}"})


@app.middleware("http")
async def request_logging(request: Request, call_next):
    request_id = str(uuid.uuid4())[:8]
    request.state.request_id = request_id
    start = time.perf_counter()
    INFLIGHT.inc()
    try:
        response = await call_next(request)
    finally:
        INFLIGHT.dec()
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-ms"] = f"{elapsed_ms:.1f}"
    logger.info(
        "rid=%s method=%s path=%s status=%s latency_ms=%.1f",
        request_id, request.method, request.url.path, response.status_code, elapsed_ms,
    )
    return response


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        backend=settings.backend,
        model=settings.base_model,
        db_games=service.db_game_count(),
    )


@app.get("/games", response_model=list[GameSummary])
async def games(limit: int = 25):
    return service.list_games(limit=limit)


@app.get("/players", response_model=list[str])
async def players(limit: int = 50):
    return service.list_players(limit=limit)


@app.post("/analyze", response_model=AnalyzeResponse)
@limiter.limit(settings.rate_limit)
async def analyze(
    request: Request,
    body: AnalyzeRequest,
    _: str = Depends(require_api_key),
):
    task = body.task.value
    start = time.perf_counter()
    try:
        result = service.generate_analysis(body)
        status_label = "ok"
    except Exception:
        REQUESTS.labels(task=task, status="error").inc()
        raise
    finally:
        elapsed = time.perf_counter() - start
        LATENCY.labels(task=task).observe(elapsed)
        rolling.observe(elapsed * 1000)

    REQUESTS.labels(task=task, status=status_label).inc()
    return AnalyzeResponse(
        task=body.task,
        analysis=result["analysis"],
        stat_sheet=result["stat_sheet"],
        model=result["model"],
        backend=result["backend"],
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
        request_id=getattr(request.state, "request_id", ""),
    )


@app.get("/stats")
async def stats():
    return {"latency": rolling.snapshot(), "backend": settings.backend}


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
