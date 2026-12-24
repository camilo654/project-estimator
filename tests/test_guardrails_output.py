from app.guardrails.output import enforce_scope_response
from app.schemas.estimation import EstimationResult, Phase


def test_enforce_scope_response_passes_through_confident_result() -> None:
    result = EstimationResult(
        summary="Clear scope for an internal dashboard with SSO.",
        confidence_pct=80,
        phases=[
            Phase(
                name="Build",
                duration_weeks=4,
                cost_eur=10000,
                summary="Implement SSO, API, and reporting views.",
            )
        ],
        total_duration_weeks=4,
        total_cost_eur=10000,
    )
    assert enforce_scope_response(result) == result


def test_enforce_scope_response_rewrites_unmarked_low_confidence_result() -> None:
    # Construct via model_construct to simulate a boundary/loosened threshold bypass.
    unmarked = EstimationResult.model_construct(
        summary="Too vague to size properly.",
        confidence_pct=20,
        phases=[
            Phase(
                name="Unknown",
                duration_weeks=2,
                cost_eur=2000,
                summary="Placeholder phase.",
            )
        ],
        total_duration_weeks=2,
        total_cost_eur=2000,
    )
    filtered = enforce_scope_response(unmarked)

    assert filtered.summary.startswith("Out of scope:")
    assert filtered.total_cost_eur == 0
    assert filtered.phases[0].name == "Not estimated"
