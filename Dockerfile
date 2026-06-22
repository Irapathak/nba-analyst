# NBA Analyst LLM — serving image (CPU/stub by default; add a GPU base for hf).
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NBA_ANALYST_BACKEND=stub \
    NBA_ANALYST_DB_PATH=/app/data/nba.sqlite

WORKDIR /app

# Install build essentials only if needed by wheels.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src

# Install the serving extra (lightweight). For real inference, build a CUDA
# base image and `pip install '.[serve,train]'` instead.
RUN pip install --upgrade pip && pip install '.[serve]'

# Seed a synthetic DB so the container is demoable out of the box.
RUN mkdir -p /app/data && python -m nba_analyst.cli synth --games 60 && \
    python -m nba_analyst.cli build-dataset || true

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["uvicorn", "nba_analyst.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
