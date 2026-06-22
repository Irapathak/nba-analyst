.PHONY: help install install-all synth ingest dataset train eval compare serve test lint fmt web-dev web-build docker-build docker-up clean

PY ?= python

help:
	@echo "Targets:"
	@echo "  install       Install base package"
	@echo "  install-all   Install with serve+eval+dev extras"
	@echo "  synth         Generate synthetic NBA data (offline)"
	@echo "  ingest        Ingest real NBA data (SEASON=2023-24)"
	@echo "  dataset       Build train/val JSONL from the DB"
	@echo "  train         Run QLoRA fine-tuning (needs [train] + GPU)"
	@echo "  eval          Run the eval suite (base vs fine-tuned)"
	@echo "  serve         Run the FastAPI server locally"
	@echo "  test / lint   Run pytest / ruff"
	@echo "  web-dev       Run the Next.js demo (web/)"

install:
	$(PY) -m pip install -e .

install-all:
	$(PY) -m pip install -e '.[serve,eval,dev]'

synth:
	$(PY) -m nba_analyst.cli synth --games 200

ingest:
	$(PY) -m nba_analyst.cli ingest --season $(or $(SEASON),2023-24) --max-games $(or $(MAX),100)

dataset:
	$(PY) -m nba_analyst.cli build-dataset

train:
	$(PY) -m nba_analyst.cli train --config configs/train.yaml

eval:
	$(PY) -m nba_analyst.cli evaluate --n 40 --report reports/eval_report.json

compare:
	$(PY) -m nba_analyst.cli compare --prompt "$(PROMPT)"

serve:
	$(PY) -m nba_analyst.cli serve --reload

test:
	$(PY) -m pytest -q

lint:
	ruff check src tests

fmt:
	ruff check src tests --fix && black src tests

web-dev:
	cd web && npm run dev

web-build:
	cd web && npm run build

docker-build:
	docker build -t nba-analyst-llm .

docker-up:
	docker compose up --build

clean:
	rm -rf data/*.sqlite* datasets/*.jsonl outputs reports/*.json reports/*.png
