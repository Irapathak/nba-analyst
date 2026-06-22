"""Prometheus metrics + a lightweight in-process p95 tracker.

`/metrics` exposes Prometheus counters/histograms (latency buckets let you
compute p95 in PromQL: histogram_quantile(0.95, ...)). `/stats` exposes a quick
rolling p50/p95/p99 for humans without a Prometheus server.
"""

from __future__ import annotations

import threading
from collections import deque

from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter(
    "nba_analyst_requests_total",
    "Total analyze requests",
    ["task", "status"],
)
LATENCY = Histogram(
    "nba_analyst_request_latency_seconds",
    "End-to-end analyze latency",
    ["task"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32),
)
INFLIGHT = Gauge("nba_analyst_inflight_requests", "Requests currently being processed")


class RollingLatency:
    """Thread-safe rolling window for p50/p95/p99 in milliseconds."""

    def __init__(self, maxlen: int = 1000):
        self._d: deque[float] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def observe(self, ms: float) -> None:
        with self._lock:
            self._d.append(ms)

    def snapshot(self) -> dict:
        with self._lock:
            data = sorted(self._d)
        n = len(data)
        if n == 0:
            return {"count": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None, "avg_ms": None}

        def pct(p: float) -> float:
            idx = min(n - 1, int(round((p / 100) * (n - 1))))
            return round(data[idx], 2)

        return {
            "count": n,
            "p50_ms": pct(50),
            "p95_ms": pct(95),
            "p99_ms": pct(99),
            "avg_ms": round(sum(data) / n, 2),
        }


rolling = RollingLatency()
