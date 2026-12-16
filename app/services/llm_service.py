"""Estimation orchestration: prompt building and dispatch to the LLM wrapper."""

from __future__ import annotations

import time
from typing import Any

import structlog

from app.context.examples import ESTIMATION_EXAMPLES, format_examples_for_prompt
from app.dependencies import get_llm_wrapper

log = structlog.get_logger()

MAX_TOKENS = 4000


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


def generate_estimation(transcription: str) -> dict[str, Any]:
    """Generate a software estimation from a meeting transcription using the LLM wrapper."""
    system_prompt = build_system_prompt()
    t0 = time.perf_counter()

    log.info("generating_estimation")

    try:
        result = _invoke_llm(
            system_prompt=system_prompt,
            user_message=transcription,
            model_override=None,
            max_tokens=MAX_TOKENS,
            thinking_budget=None,
        )
    except LLMServiceError:
        raise
    except Exception as exc:
        log.error("llm_call_failed", error=str(exc), error_type=type(exc).__name__)
        raise LLMServiceError(f"LLM call failed: {exc}") from exc

    result["latency_ms"] = int((time.perf_counter() - t0) * 1000)
    result["cost_usd"] = round(float(result.get("cost_usd", 0.0)), 6)
    result.setdefault("cache_hit", False)
    result.setdefault("finish_reason", "stop")

    return result
