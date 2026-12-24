from types import SimpleNamespace
from unittest.mock import MagicMock

from app.cache.semantic import EstimationSemanticCache
from app.schemas.estimation import (
    DetailLevel,
    EstimationRequest,
    EstimationResult,
    OutputFormat,
    Phase,
    ProjectType,
)


def _sample_request(description: str = "Build an internal analytics portal.") -> EstimationRequest:
    return EstimationRequest(
        description=description,
        project_type=ProjectType.INTERNAL_TOOL,
        detail_level=DetailLevel.MEDIUM,
        output_format=OutputFormat.PHASES_TABLE,
    )


def _sample_result() -> EstimationResult:
    return EstimationResult(
        summary="Internal analytics portal with SSO and dashboards.",
        confidence_pct=85,
        phases=[
            Phase(
                name="Build",
                duration_weeks=4,
                cost_eur=10000,
                summary="Implement auth, ingestion, and charts.",
            )
        ],
        total_duration_weeks=4,
        total_cost_eur=10000,
    )


def _make_cache(
    monkeypatch,
    *,
    query_results: list[dict] | None = None,
    threshold: float = 0.85,
    log_only: bool = False,
) -> tuple[EstimationSemanticCache, MagicMock]:
    fake_index = MagicMock()
    fake_index.query.return_value = query_results or []

    monkeypatch.setattr(
        "redisvl.index.SearchIndex.from_dict",
        lambda _schema, **_kwargs: fake_index,
    )
    vectorizer = SimpleNamespace(embed=lambda _text: [0.1, 0.2, 0.3])
    cache = EstimationSemanticCache(
        redis_client=MagicMock(),
        vectorizer=vectorizer,
        threshold=threshold,
        log_only=log_only,
    )
    return cache, fake_index


def test_bucket_for_encodes_version_and_form_knobs() -> None:
    req = _sample_request()
    assert (
        EstimationSemanticCache.bucket_for(req, "v2")
        == "v2:internal_tool:medium:phases_table"
    )


def test_semantic_cache_lookup_returns_hit_above_threshold(monkeypatch) -> None:
    result = _sample_result()
    cache, _ = _make_cache(
        monkeypatch,
        query_results=[
            {"result_json": result.model_dump_json(), "vector_distance": "0.08"}
        ],
        threshold=0.85,
    )
    hit = cache.lookup(_sample_request(), "v1")
    assert hit == result


def test_semantic_cache_lookup_returns_none_below_threshold(monkeypatch) -> None:
    result = _sample_result()
    cache, _ = _make_cache(
        monkeypatch,
        query_results=[
            {"result_json": result.model_dump_json(), "vector_distance": "0.35"}
        ],
        threshold=0.85,
    )
    assert cache.lookup(_sample_request(), "v1") is None


def test_semantic_cache_log_only_never_serves_hit(monkeypatch) -> None:
    result = _sample_result()
    cache, _ = _make_cache(
        monkeypatch,
        query_results=[
            {"result_json": result.model_dump_json(), "vector_distance": "0.02"}
        ],
        threshold=0.85,
        log_only=True,
    )
    assert cache.lookup(_sample_request(), "v1") is None


def test_semantic_cache_store_loads_payload_into_index(monkeypatch) -> None:
    cache, fake_index = _make_cache(monkeypatch)
    cache.store(_sample_request(), _sample_result(), "v1")
    fake_index.load.assert_called_once()
    payload = fake_index.load.call_args.args[0]
    assert payload[0]["bucket"] == "v1:internal_tool:medium:phases_table"
