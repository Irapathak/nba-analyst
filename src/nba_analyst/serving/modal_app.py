"""Deploy the serving API on Modal (https://modal.com) with a GPU.

    pip install modal
    modal token new
    modal deploy -m nba_analyst.serving.modal_app

This builds an image with the [serve,train] extras, mounts the model + DB, and
serves the same FastAPI `app` behind a Modal web endpoint with a GPU attached so
the "hf" backend can run Llama 3.1 8B. Set secrets (HF token, API keys, adapter)
via Modal secrets.
"""

from __future__ import annotations

import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "fastapi>=0.111",
        "uvicorn[standard]>=0.29",
        "slowapi>=0.1.9",
        "prometheus-client>=0.20",
        "pydantic>=2.6",
        "pydantic-settings>=2.2",
        "pandas>=2.1",
        "torch>=2.3",
        "transformers>=4.43",
        "peft>=0.11",
        "accelerate>=0.31",
        "bitsandbytes>=0.43",
    )
    # Ship the package source into the image.
    .add_local_python_source("nba_analyst")
)

app = modal.App("nba-analyst-llm")

# Persisted volume for the SQLite DB + fine-tuned adapter.
volume = modal.Volume.from_name("nba-analyst-data", create_if_missing=True)

# Configure these via: modal secret create nba-analyst-secrets ...
secrets = [modal.Secret.from_name("nba-analyst-secrets")]


@app.function(
    image=image,
    gpu="A10G",
    volumes={"/data": volume},
    secrets=secrets,
    min_containers=0,
    timeout=600,
)
@modal.asgi_app()
def fastapi_app():
    import os

    # Point the app at the mounted volume for DB + adapter, default to the hf backend.
    os.environ.setdefault("NBA_ANALYST_DB_PATH", "/data/nba.sqlite")
    os.environ.setdefault("NBA_ANALYST_BACKEND", "hf")
    os.environ.setdefault("NBA_ANALYST_ADAPTER_PATH", "/data/adapter")

    from nba_analyst.serving.api import app as fastapi

    return fastapi
