import asyncio
from collections.abc import AsyncIterator
from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query
from sse_starlette.sse import EventSourceResponse

from app.dependencies import get_llm_wrapper
from app.guardrails.input import InputGuardrailViolation
from app.schemas.estimation import (
    EstimationRequest,
    EstimationResponse,
    StreamEstimationRequest,
)
from app.services.llm_service import (
    LLMServiceError,
    build_system_prompt,
    generate_estimation,
)
from app.services.llm_wrapper import LLMWrapper

log = structlog.get_logger()

router = APIRouter(prefix="/api/v1", tags=["estimations"])


@router.post("/estimate", response_model=EstimationResponse)
async def create_estimation(
    request: EstimationRequest,
    prompt_version: str = Query(default="v1", pattern=r"^v\d+$"),
) -> EstimationResponse:
    """Receive structured project parameters and return a software project estimation."""
    try:
        result = generate_estimation(request, prompt_version=prompt_version)
    except InputGuardrailViolation as exc:
        log.warning("input_guardrail_rejected", reason=exc.reason)
        raise HTTPException(
            status_code=400,
            detail={"message": exc.message, "reason": exc.reason},
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except LLMServiceError as exc:
        log.error("estimation_endpoint_error", error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc))

    return EstimationResponse(**result)


@router.post("/estimate/stream")
async def create_estimation_stream(
    request: StreamEstimationRequest,
    wrapper: Annotated[LLMWrapper, Depends(get_llm_wrapper)],
) -> EventSourceResponse:
    """Stream a software estimation token by token via Server-Sent Events."""
    system_prompt = build_system_prompt()

    async def event_generator() -> AsyncIterator[dict]:
        loop = asyncio.get_running_loop()
        chunks = wrapper.complete_stream(
            system_prompt=system_prompt,
            user_message=request.transcription,
            model_override=request.model,
            max_tokens=request.max_tokens,
        )

        def _next_chunk() -> str | None:
            try:
                return next(chunks)
            except StopIteration:
                return None
            except Exception as exc:
                log.error("estimate_stream_failed", error=str(exc), error_type=type(exc).__name__)
                raise

        try:
            while True:
                chunk = await loop.run_in_executor(None, _next_chunk)
                if chunk is None:
                    break
                if chunk:
                    yield {"event": "token", "data": chunk}
            yield {"event": "done", "data": "[DONE]"}
        except Exception as exc:  # noqa: BLE001 — surface as SSE error event
            yield {"event": "error", "data": str(exc)}

    return EventSourceResponse(event_generator())
