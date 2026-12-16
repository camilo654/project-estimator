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


def test_estimate_endpoint_returns_wrapper_metadata(
    client: TestClient,
    call_log: list[dict],
) -> None:
    payload = {"transcription": "We need an internal web platform with auth and dashboard. " * 2}
    response = client.post("/api/v1/estimate", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "gpt-4o-mini"
    assert body["provider"] == "openai"
    assert body["finish_reason"] == "stop"
    assert body["usage"]["total_tokens"] == 1801
    assert body["cache_hit"] is False
    assert body["cost_usd"] == pytest.approx(0.000525)
    assert body["latency_ms"] >= 0
    assert len(call_log) == 1
    assert call_log[0]["user_message"] == payload["transcription"]


def test_estimate_endpoint_propagates_cache_hit(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(llm_service, "_invoke_llm", lambda **_: _fake_response(cache_hit=True))

    response = client.post("/api/v1/estimate", json={"transcription": "x" * 60})
    assert response.status_code == 200
    assert response.json()["cache_hit"] is True


def test_estimate_endpoint_rejects_short_transcription(client: TestClient) -> None:
    response = client.post("/api/v1/estimate", json={"transcription": "too short"})
    assert response.status_code == 422


def test_estimate_endpoint_returns_500_on_llm_error(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_llm(**_kwargs) -> dict:
        raise RuntimeError("upstream unavailable")

    monkeypatch.setattr(llm_service, "_invoke_llm", failing_llm)

    response = client.post("/api/v1/estimate", json={"transcription": "x" * 60})
    assert response.status_code == 500
    assert "upstream unavailable" in response.json()["detail"]
