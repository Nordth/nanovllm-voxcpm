from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.schemas.http import ErrorResponse, HealthResponse

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness probe",
)
async def health() -> HealthResponse:
    """Liveness probe."""

    return HealthResponse()


@router.get(
    "/ready",
    response_model=HealthResponse,
    summary="Readiness probe",
    responses={
        503: {
            "description": "Model is still loading",
            "model": ErrorResponse,
        }
    },
)
async def ready(request: Request) -> HealthResponse:
    """Return 200 only after the model server is ready."""

    if not getattr(request.app.state, "ready", False):
        raise HTTPException(status_code=503, detail="not ready")
    return HealthResponse()


@router.post(
    "/warm",
    response_model=HealthResponse,
    summary="Build the deferred model now",
    responses={
        503: {
            "description": "Model load failed",
            "model": ErrorResponse,
        }
    },
)
async def warm(request: Request) -> HealthResponse:
    """Build the model if it was deferred (``NANOVLLM_DEFER_MODEL=1``) and wait until ready.

    Idempotent: on an already-warm service this returns immediately, so it is
    safe to call on pre-started external services too.
    """

    server = getattr(request.app.state, "server", None)
    if server is None:
        raise HTTPException(status_code=503, detail="server not started")
    try:
        await server.warm()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"warm failed: {exc}") from exc
    request.app.state.ready = True
    return HealthResponse()
