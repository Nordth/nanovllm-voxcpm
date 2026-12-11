from __future__ import annotations

# E402 is expected here: _T0 must precede the heavy imports below so the lifespan
# can report how long importing them and creating the app took.
# ruff: noqa: E402

import time

_T0 = time.perf_counter()

from fastapi import FastAPI

from app.api.api import api_router
from app.core.config import load_config
from app.core.lifespan import build_lifespan
from app.core.metrics import install_metrics


def create_app() -> FastAPI:
    cfg = load_config()
    app = FastAPI(
        title="nano-vllm VoxCPM Service",
        version="0.1.0",
        description=(
            "Production-oriented FastAPI wrapper for nano-vllm-voxcpm. "
            "See /docs for interactive API docs and /openapi.json for the OpenAPI schema."
        ),
        openapi_tags=[
            {"name": "health", "description": "Liveness and readiness probes."},
            {"name": "info", "description": "Model and instance metadata."},
            {"name": "metrics", "description": "Prometheus metrics."},
            {"name": "lora", "description": "Runtime LoRA adapter management."},
            {
                "name": "latents",
                "description": "Encode prompt audio to prompt latents.",
            },
            {
                "name": "generation",
                "description": "Text-to-speech generation (streaming MP3 or PCM).",
            },
        ],
        lifespan=build_lifespan(cfg, t0=_T0),
    )
    app.state.cfg = cfg
    install_metrics(app)
    app.include_router(api_router)
    return app


app = create_app()
