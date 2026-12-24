import pytest
from pydantic import ValidationError

from app.schemas.estimation import EstimationResult, Phase


def _sample_phase(cost_eur: int = 5000) -> Phase:
    return Phase(
        name="Core Implementation",
        duration_weeks=2,
        cost_eur=cost_eur,
        summary="Build API endpoints, database models, and tests.",
    )


def test_estimation_result_validates_matching_phase_sum() -> None:
    result = EstimationResult(
        summary="Well-scoped web SaaS estimation with two delivery phases.",
        confidence_pct=75,
        phases=[_sample_phase(4000), _sample_phase(6000)],
        total_duration_weeks=4,
        total_cost_eur=10000,
    )
    assert result.total_cost_eur == 10000


def test_estimation_result_rejects_mismatched_phase_sum() -> None:
    with pytest.raises(ValidationError, match="does not match total_cost_eur"):
        EstimationResult(
            summary="Well-scoped web SaaS estimation with mismatched totals.",
            confidence_pct=75,
            phases=[_sample_phase(4000), _sample_phase(6000)],
            total_duration_weeks=4,
            total_cost_eur=12000,
        )


def test_low_confidence_requires_out_of_scope_prefix() -> None:
    with pytest.raises(ValidationError, match="Out of scope:"):
        EstimationResult(
            summary="Vague description without explicit out-of-scope prefix.",
            confidence_pct=20,
            phases=[_sample_phase(0)],
            total_duration_weeks=1,
            total_cost_eur=0,
        )

    valid_refusal = EstimationResult(
        summary="Out of scope: the description does not specify any software deliverable.",
        confidence_pct=10,
        phases=[_sample_phase(0)],
        total_duration_weeks=1,
        total_cost_eur=0,
    )
    assert valid_refusal.confidence_pct == 10
