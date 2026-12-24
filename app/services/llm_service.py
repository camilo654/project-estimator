"""Estimation orchestration: prompt building and dispatch to the LLM wrapper."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import structlog

from app.cache.semantic import EstimationSemanticCache
from app.context.examples import ESTIMATION_EXAMPLES, format_examples_for_prompt
from app.dependencies import get_cache, get_llm_wrapper, get_semantic_cache
from app.guardrails.input import check_input
from app.guardrails.output import enforce_scope_response
from app.prompts.loader import render_estimation_prompt
from app.schemas.estimation import EstimationRequest, EstimationResult
from app.services.cache import EstimationCache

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


def _exact_cache_key(request: EstimationRequest, prompt_version: str, model: str) -> str:
    """Deterministic SHA-256 key over typed request, prompt_version, and model."""
    payload = json.dumps(
        {
            "description": request.description,
            "project_type": request.project_type.value,
            "detail_level": request.detail_level.value,
            "output_format": request.output_format.value,
            "reference_projects": (
                [p.model_dump() for p in request.reference_projects]
                if request.reference_projects
                else None
            ),
            "prompt_version": prompt_version,
            "model": model,
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(payload.encode()).hexdigest()
    return f"estimation:v2:{digest}"


def generate_estimation(
    request: EstimationRequest,
    prompt_version: str = PROMPT_VERSION,
    openai_client: Any | None = None,
    exact_cache: EstimationCache | None = None,
    semantic_cache: EstimationSemanticCache | None = None,
) -> dict[str, Any]:
    """Generate a structured software estimation with guardrails and two-tier cache."""
    # 1. Input guardrails run before any cache lookup.
    check_input(request.description, openai_client=openai_client)

    cache = exact_cache if exact_cache is not None else get_cache()
    sem_cache = semantic_cache if semantic_cache is not None else get_semantic_cache()
    model_name = get_llm_wrapper().primary_model

    # 2. Exact-match cache lookup.
    cache_key = _exact_cache_key(request, prompt_version, model_name)
    cached = cache.get(cache_key)
    if cached:
        log.info("estimation_cache_hit", kind="exact", key_prefix=cache_key[:24])
        return {
            "result": EstimationResult.model_validate(cached["result"]),
            "prompt_version": prompt_version,
            "cached": True,
        }

    # 3. Semantic cache lookup.
    if sem_cache is not None:
        semantic_hit = sem_cache.lookup(request, prompt_version)
        if semantic_hit is not None:
            log.info("estimation_cache_hit", kind="semantic")
            return {
                "result": semantic_hit,
                "prompt_version": prompt_version,
                "cached": True,
            }

    # 4. Render versioned prompt and call structured LLM.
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

    # 5. Output guardrail filter.
    result = enforce_scope_response(result)

    # 6. Persist in both caches only after validation succeeds.
    cache.set(
        cache_key,
        {
            "result": result.model_dump(mode="json"),
            "prompt_version": prompt_version,
        },
    )
    if sem_cache is not None:
        sem_cache.store(request, result, prompt_version)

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
