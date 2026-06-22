# NBA Analyst LLM — fine-tuned · evaluated · deployed

An end-to-end system that fine-tunes an open-source LLM (**Llama 3.1 8B Instruct**, QLoRA)
on real NBA data to produce **expert game analysis, player comparisons, and predictive
commentary** — wrapped in a rigorous **eval suite**, a production-style **FastAPI** service,
and a live **Next.js** demo.

```
 ESPN / nba_api ─▶ SQLite warehouse ─▶ (stats in → analysis out) pairs
        Layer 1 · data pipeline
                                   │
                                   ▼
        Layer 2 · QLoRA fine-tune (Llama 3.1) ──W&B──▶ loss curves, base-vs-tuned
                                   │
                                   ▼
        Layer 3 · eval suite: factual accuracy · hallucination rate · ROUGE · LLM-judge
                                   │
                                   ▼
        Layer 4 · FastAPI (auth · rate limit · logging · Prometheus p95) ─▶ Modal / Docker
                                   │
                                   ▼
        Layer 5 · Next.js demo (game id / player name → analysis) ─▶ Vercel
```

Every layer **runs today** against a built-in synthetic-but-consistent dataset, so the
pipeline, evals, API, and demo work offline with **no GPU**. Swap in real data + a GPU to
train and serve the actual model.

---

## Quickstart (offline, no GPU)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[serve,eval,dev]'

nba-analyst synth --games 200        # generate a consistent NBA dataset
nba-analyst build-dataset            # build train/val pairs (datasets/*.jsonl)
nba-analyst evaluate --n 40          # base vs fine-tuned eval report
nba-analyst serve                    # FastAPI at http://localhost:8000/docs

# In another shell — the live demo:
cd web && cp .env.example .env.local && npm install && npm run dev   # http://localhost:3000
```

The API defaults to the `stub` backend (a deterministic, stat-grounded generator) so the
whole stack is demoable without a model. Set `NBA_ANALYST_BACKEND=hf` + an adapter to serve
the real fine-tuned Llama 3.1.

---

## Layer 1 · Data pipeline  `pandas · BeautifulSoup · SQLite · nba_api`

- `nba-analyst ingest --season 2023-24 --max-games 100` pulls games, team/player box scores,
  and play-by-play from `stats.nba.com` (via `nba_api`) with retry/backoff + polite rate
  limiting, into a normalized **SQLite** warehouse (`src/nba_analyst/data/db.py`).
- `nba-analyst synth --games 200` generates an **internally-consistent** synthetic dataset
  (team totals == sum of player rows) so factual evals are meaningful offline.
- `nba-analyst build-dataset` turns stats into instruction pairs across **three tasks**:
  `game_analysis`, `player_comparison`, `predictive_commentary`. Each record stores a compact
  `facts` blob used later for factual-accuracy checks. Targets come from grounded templates,
  or a **teacher LLM** (`--teacher`, distillation) for richer style.

## Layer 2 · Fine-tuning  `HuggingFace · LoRA/QLoRA · Weights & Biases`

- `src/nba_analyst/training/train_qlora.py`: 4-bit **QLoRA** SFT with TRL, training only on the
  assistant tokens (`DataCollatorForCompletionOnlyLM`) to learn analysis *style*, not memorize
  stat sheets.
- Overfitting guardrails: held-out **eval_loss** every N steps, cosine LR decay, small LoRA
  rank, `load_best_model_at_end`. Loss curves stream to **W&B**.
- `notebooks/finetune_colab.ipynb`: one-click Colab (T4/A100) — install → train → compare →
  push adapter. Config in `configs/train.yaml`.

```bash
pip install -e '.[train]'            # GPU
nba-analyst train --config configs/train.yaml
nba-analyst compare --prompt "$(sed -n '1p' datasets/val.jsonl | python -c 'import sys,json;print(json.load(sys.stdin)["input"])')"
```

## Layer 3 · Eval suite  *(the differentiator)*  `LLM-as-judge · ROUGE · custom metrics`

`nba-analyst evaluate --n 40 --adapter outputs/llama3-nba-qlora` produces a JSON report +
console table + chart, comparing **base vs fine-tuned**:

| Metric | What it measures | Needs LLM? |
|---|---|---|
| `factual_accuracy` | winner named correctly, final score correct, top scorer mentioned | No |
| `number_grounding` | fraction of numbers in the text that match real stats | No |
| `hallucination_rate` | ungrounded numbers + fabricated player names | No |
| `rouge_l` | surface overlap with reference (style proxy) | No |
| `judge_overall` | rubric scores (accuracy/insight/fluency, 1–5) | Yes |
| `expert_preference` | pairwise A/B vote, position-bias-corrected | Yes |

Objective metrics need no API key. Set `OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL`)
to enable the LLM judge. Report lands in `reports/eval_report.json`.

## Layer 4 · Serving & API  `FastAPI · Modal · Docker · Prometheus`

- `POST /analyze` (game id or player names → analysis), `GET /games`, `GET /players`,
  `GET /health`, `GET /stats` (rolling p50/p95/p99), `GET /metrics` (Prometheus).
- **Auth** via `X-API-Key`, **rate limiting** per key (`slowapi`), **request logging** with
  request IDs, and **latency histograms** (`histogram_quantile(0.95, …)` in PromQL).
- Deploy: `docker compose up --build`, or **Modal** with a GPU:
  `modal deploy -m nba_analyst.serving.modal_app`.

```bash
curl -s -X POST localhost:8000/analyze -H 'X-API-Key: dev-key-change-me' \
  -H 'Content-Type: application/json' \
  -d '{"task":"game_analysis","game_id":"0022300001"}' | jq
```

## Layer 5 · Live demo  `Next.js · Vercel`

`web/` is a Next.js 14 (App Router + Tailwind) UI: pick a task, enter a game id or two
players, get analysis back with latency + the underlying stat sheet. API calls go through a
**server-side proxy route** (`web/app/api/*`) so the API key never reaches the browser.
Deploy on Vercel and set `API_BASE_URL` + `DEMO_API_KEY` as project env vars.

---

## Configuration

All settings are env-driven (prefix `NBA_ANALYST_`). Copy `.env.example` → `.env`. Key ones:
`NBA_ANALYST_BACKEND` (`stub`|`hf`|`openai`), `NBA_ANALYST_ADAPTER_PATH`, `NBA_ANALYST_API_KEYS`,
`NBA_ANALYST_RATE_LIMIT`, `OPENAI_API_KEY`, `WANDB_PROJECT`.

## Project layout

```
src/nba_analyst/
  data/        Layer 1 — ingest, db, synthetic, facts, templates, build_dataset
  training/    Layer 2 — train_qlora, config, prompts, data
  eval/        Layer 3 — metrics, judge, run_eval, compare
  serving/     Layer 4 — api, auth, metrics, service, schemas, modal_app
  inference.py shared model client (hf/openai/stub)
  cli.py       `nba-analyst` command
web/           Layer 5 — Next.js demo
notebooks/     Colab fine-tuning notebook
tests/         pytest suite (data integrity, dataset, metrics, inference, API)
```

## Dev

```bash
make install-all   # extras
make test          # pytest
make lint          # ruff
```

## Notes & honesty

- The default offline experience uses **synthetic** stats and a **stub** generator so the
  whole system is reproducible without a GPU or API keys. The *before/after* eval numbers
  from the stub demonstrate that the eval harness works; **real** numbers come from training
  Llama 3.1 (`[train]` extra) and running with `NBA_ANALYST_BACKEND=hf`.
- `stats.nba.com` is unofficial/rate-limited; ingestion is best-effort with backoff.

MIT licensed.
