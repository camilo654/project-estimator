"""Estimation orchestration: prompt building and dispatch to the LLM wrapper."""

from __future__ import annotations

from typing import Any

import structlog

from app.context.examples import ESTIMATION_EXAMPLES, format_examples_for_prompt
from app.dependencies import get_llm_wrapper
from app.guardrails.input import check_input
from app.guardrails.output import enforce_scope_response
from app.prompts.loader import render_estimation_prompt
from app.schemas.estimation import EstimationRequest, EstimationResult

log = structlog.get_logger()

MAX_TOKENS = 4000
PROMPT_VERSION = "v1"


class LLMServiceError(Exception):
    """Raised when the LLM provider call fails."""


def build_system_prompt() -> str:
    """Construct the system prompt with role definition and reference examples."""
    examples_text = format_examples_for_prompt(ESTIMATION_EXAMPLES)
    return (
        "You are a senior software consultant with 15+ years of experience in project "
        "estimation. Your task is to produce a detailed software project estimation based "
        "on a meeting transcription provided by the user.\n\n"
        "Below are reference estimations from previous projects. Use them as a guide for "
        "structure, level of detail, and realistic pricing. Adapt the content to match the "
        "specific project described in the transcription.\n\n"
        "Your output MUST follow this exact format:\n"
        "- Project title as an H2 heading\n"
        "- A task breakdown table with columns: Task, Hours, Cost (EUR)\n"
        "- Total hours\n"
        "- Total cost in EUR\n"
        "- Recommended team composition\n"
        "- Estimated duration in weeks\n\n"
        "Use a developer rate of approximately 62.50 EUR/hour (500 EUR/day) and a designer "
        "rate of approximately 50 EUR/hour (400 EUR/day). Provide realistic, well-justified "
        "numbers.\n\n"
        f"{examples_text}"
    )


def _invoke_llm(
    *,
    system_prompt: str,
    user_message: str,
    model_override: str | None = None,
    max_tokens: int = MAX_TOKENS,
    thinking_budget: int | None = None,
) -> dict[str, Any]:
    """Single seam through which every LLM call passes. Tests monkeypatch this."""
    wrapper = get_llm_wrapper()
    return wrapper.complete(
        system_prompt=system_prompt,
        user_message=user_message,
        model_override=model_override,
        max_tokens=max_tokens,
        thinking_budget=thinking_budget,
    )


def _invoke_llm_structured(
    *,
    system_prompt: str,
    user_message: str,
    model_override: str | None = None,
    max_tokens: int = MAX_TOKENS,
) -> tuple[EstimationResult, dict[str, Any]]:
    """Single seam for structured LLM calls. Tests monkeypatch this."""
    wrapper = get_llm_wrapper()
    return wrapper.complete_structured(
        system_prompt=system_prompt,
        user_message=user_message,
        response_model=EstimationResult,
        model_override=model_override,
        max_tokens=max_tokens,
    )


def generate_estimation(
    request: EstimationRequest,
    prompt_version: str = PROMPT_VERSION,
    openai_client: Any | None = None,
) -> dict[str, Any]:
    """Generate a structured software estimation from request parameters."""
    check_input(request.description, openai_client=openai_client)

    system_prompt, user_message = render_estimation_prompt(request, version=prompt_version)

    log.info(
        "generating_estimation",
        prompt_version=prompt_version,
        project_type=request.project_type.value,
        detail_level=request.detail_level.value,
        output_format=request.output_format.value,
    )

    try:
        result, meta = _invoke_llm_structured(
            system_prompt=system_prompt,
            user_message=user_message,
            model_override=None,
            max_tokens=MAX_TOKENS,
        )
    except LLMServiceError:
        raise
    except Exception as exc:
        log.error("llm_call_failed", error=str(exc), error_type=type(exc).__name__)
        raise LLMServiceError(f"LLM call failed: {exc}") from exc

    result = enforce_scope_response(result)

    log.info(
        "estimation_generated",
        prompt_version=prompt_version,
        confidence_pct=result.confidence_pct,
        total_cost_eur=result.total_cost_eur,
        phases=len(result.phases),
        **meta,
    )
    return {
        "result": result,
        "prompt_version": prompt_version,
        "cached": False,
    }
