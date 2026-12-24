from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import llm_service


def _fake_response(*, cache_hit: bool = False, finish_reason: str = "stop") -> dict:
    return {
        "estimation": "## Sample Project\n\nTotal hours: 100",
        "model": "gpt-4o-mini",
        "provider": "openai",
        "finish_reason": finish_reason,
        "usage": {"input_tokens": 1234, "output_tokens": 567, "total_tokens": 1801},
        "latency_ms": 12,
        "cost_usd": 0.000525,
        "cache_hit": cache_hit,
    }


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def call_log(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[dict]]:
    """Replace the LLM seam with a recording fake. Returns the list of calls."""
    calls: list[dict] = []

    def fake(
        *,
        system_prompt: str,
        user_message: str,
        model_override: str | None,
        max_tokens: int,
        thinking_budget: int | None,
    ) -> dict:
        calls.append(
            {
                "system_prompt": system_prompt,
                "user_message": user_message,
                "model_override": model_override,
                "max_tokens": max_tokens,
                "thinking_budget": thinking_budget,
            }
        )
        return _fake_response()

    monkeypatch.setattr(llm_service, "_invoke_llm", fake)
    yield calls


def _valid_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "description": "We need an internal web platform with auth and dashboard.",
        "project_type": "internal_tool",
        "detail_level": "medium",
        "output_format": "phases_table",
    }
    payload.update(overrides)
    return payload


def test_estimate_endpoint_returns_text_and_prompt_version(
    client: TestClient,
    call_log: list[dict],
) -> None:
    payload = _valid_payload()
    response = client.post("/api/v1/estimate", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "## Sample Project\n\nTotal hours: 100"
    assert body["prompt_version"] == "v1"
    assert len(call_log) == 1
    assert str(payload["description"]) in call_log[0]["user_message"]
    assert "internal_tool" in call_log[0]["user_message"]


def test_estimate_endpoint_rejects_short_description(client: TestClient) -> None:
    response = client.post("/api/v1/estimate", json=_valid_payload(description="too short"))
    assert response.status_code == 422


def test_estimate_endpoint_rejects_invalid_enum(client: TestClient) -> None:
    response = client.post("/api/v1/estimate", json=_valid_payload(project_type="blockchain"))
    assert response.status_code == 422


def test_estimate_endpoint_returns_500_on_llm_error(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_llm(**_kwargs) -> dict:
        raise RuntimeError("upstream unavailable")

    monkeypatch.setattr(llm_service, "_invoke_llm", failing_llm)

    response = client.post("/api/v1/estimate", json=_valid_payload())
    assert response.status_code == 500
    assert "upstream unavailable" in response.json()["detail"]


def test_estimate_endpoint_supports_prompt_version_query_param(
    client: TestClient,
    call_log: list[dict],
) -> None:
    response = client.post("/api/v1/estimate?prompt_version=v2", json=_valid_payload())

    assert response.status_code == 200
    body = response.json()
    assert body["prompt_version"] == "v2"
    assert "Benchmark A" in call_log[0]["system_prompt"]


def test_estimate_endpoint_returns_404_for_unknown_prompt_version(client: TestClient) -> None:
    response = client.post("/api/v1/estimate?prompt_version=v99", json=_valid_payload())
    assert response.status_code == 404
