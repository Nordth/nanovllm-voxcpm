from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from huggingface_hub import snapshot_download

from nanovllm_voxcpm.llm import VoxCPM

from app.core.config import ServiceConfig, materialize_lora_config

SERVER_FACTORY = VoxCPM.from_pretrained


def _read_model_architecture(model_path: str) -> str:
    resolved_model_path = os.path.expanduser(model_path)
    if not os.path.isdir(resolved_model_path):
        resolved_model_path = snapshot_download(repo_id=model_path)
    config_file = os.path.join(resolved_model_path, "config.json")
    if not os.path.isfile(config_file):
        raise FileNotFoundError(f"Config file `{config_file}` not found")
    with open(config_file, encoding="utf-8") as f:
        config = json.load(f)
    architecture = config.get("architecture")
    if not isinstance(architecture, str) or architecture == "":
        raise RuntimeError(f"Config file `{config_file}` must define architecture")
    return architecture


def build_lifespan(cfg: ServiceConfig, t0: float | None = None):
    """Build the FastAPI lifespan context manager with [startup] stage timings.

    Args:
        cfg: Service configuration used to load the model and LoRA adapters.
        t0: ``time.perf_counter()`` taken at process start (first line of
            ``app.main``); when provided, the first [startup] line reports the
            time spent importing modules and creating the app since then.

    Returns:
        Async context manager used as the FastAPI ``lifespan`` hook.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if t0 is not None:
            print(f"[startup] imports + app creation: {time.perf_counter() - t0:.2f}s", flush=True)

        stage_start = time.perf_counter()
        model_architecture = None
        lora_config = None
        if cfg.lora is not None:
            model_architecture = _read_model_architecture(cfg.model_path)
            lora_config = materialize_lora_config(cfg.lora, model_architecture)
        print(f"[startup] config + materialize_lora: {time.perf_counter() - stage_start:.2f}s", flush=True)

        stage_start = time.perf_counter()
        server = SERVER_FACTORY(
            model=cfg.model_path,
            max_num_batched_tokens=cfg.server_pool.max_num_batched_tokens,
            max_num_seqs=cfg.server_pool.max_num_seqs,
            max_model_len=cfg.server_pool.max_model_len,
            gpu_memory_utilization=cfg.server_pool.gpu_memory_utilization,
            enforce_eager=cfg.server_pool.enforce_eager,
            devices=list(cfg.server_pool.devices),
            inference_timesteps=cfg.server_pool.inference_timesteps,
            lora_config=lora_config,
        )
        print(f"[startup] SERVER_FACTORY (model load): {time.perf_counter() - stage_start:.2f}s", flush=True)
        app.state.server = server
        app.state.model_architecture = model_architecture
        app.state.ready = False

        try:
            if os.environ.get("NANOVLLM_DEFER_MODEL", "") == "1":
                # Deferred mode (set only by our client spawn): the child is
                # parked before VoxCPM2ServerImpl, so there is nothing to wait
                # for — POST /warm builds the model and flips ready.
                print("[startup] model load deferred (NANOVLLM_DEFER_MODEL=1): POST /warm to build", flush=True)
                yield
            else:
                stage_start = time.perf_counter()
                await server.wait_for_ready()
                print(f"[startup] wait_for_ready: {time.perf_counter() - stage_start:.2f}s", flush=True)
                if t0 is not None:
                    print(f"[startup] ready: total {time.perf_counter() - t0:.2f}s since process start", flush=True)

                app.state.ready = True
                yield
        finally:
            app.state.ready = False
            await server.stop()
            if getattr(app.state, "server", None) is server:
                delattr(app.state, "server")
            if getattr(app.state, "model_architecture", None) is model_architecture:
                delattr(app.state, "model_architecture")

    return lifespan
