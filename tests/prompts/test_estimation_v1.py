import pytest
import structlog.testing

from app.prompts.loader import render_estimation_prompt
from app.schemas.estimation import (
    DetailLevel,
    EstimationRequest,
    OutputFormat,
    ProjectType,
    ReferenceProject,
)


def _make_request(
    *,
    project_type: ProjectType = ProjectType.WEB_SAAS,
    detail_level: DetailLevel = DetailLevel.MEDIUM,
    output_format: OutputFormat = OutputFormat.PHASES_TABLE,
    description: str = "Build a customer portal with SSO, billing, and usage analytics.",
) -> EstimationRequest:
    return EstimationRequest(
        description=description,
        project_type=project_type,
        detail_level=detail_level,
        output_format=output_format,
    )


def test_user_prompt_wraps_literal_description_in_project_description_block() -> None:
    description = "Multi-warehouse inventory sync with barcode scanners and ERP webhooks."
    req = _make_request(description=description)

    _, user = render_estimation_prompt(req, version="v1")

    expected_block = f"<project_description>\n{description}\n</project_description>"
    assert expected_block in user


def test_system_prompt_includes_format_keyword_only_for_matching_output_format() -> None:
    phases_req = _make_request(output_format=OutputFormat.PHASES_TABLE)
    narrative_req = _make_request(output_format=OutputFormat.NARRATIVE)

    phases_system, _ = render_estimation_prompt(phases_req, version="v1")
    narrative_system, _ = render_estimation_prompt(narrative_req, version="v1")

    assert "phases_table" in phases_system
    assert "phases_table" not in narrative_system


def test_system_prompt_includes_per_phase_assumptions_only_when_detailed() -> None:
    detailed_req = _make_request(detail_level=DetailLevel.DETAILED)
    summary_req = _make_request(detail_level=DetailLevel.SUMMARY)

    detailed_system, _ = render_estimation_prompt(detailed_req, version="v1")
    summary_system, _ = render_estimation_prompt(summary_req, version="v1")

    assert "List explicit assumptions per phase" in detailed_system
    assert "List explicit assumptions per phase" not in summary_system


@pytest.mark.parametrize("output_format", list(OutputFormat))
@pytest.mark.parametrize("detail_level", list(DetailLevel))
def test_render_estimation_prompt_all_enum_combinations(
    output_format: OutputFormat,
    detail_level: DetailLevel,
) -> None:
    req = _make_request(output_format=output_format, detail_level=detail_level)
    system, user = render_estimation_prompt(req, version="v1")

    assert system
    assert user
    assert "Reference Example 1" in system


def test_render_estimation_prompt_rejects_unknown_version() -> None:
    req = _make_request()
    with pytest.raises(FileNotFoundError, match="Prompt version directory not found"):
        render_estimation_prompt(req, version="v99")


def test_render_estimation_prompt_v2_uses_distinct_tone_and_benchmarks() -> None:
    req = _make_request()
    v1_system, _ = render_estimation_prompt(req, version="v1")
    v2_system, _ = render_estimation_prompt(req, version="v2")

    assert "Benchmark A" in v2_system
    assert "contingency buffer" in v2_system
    assert v1_system != v2_system


def test_user_prompt_renders_reference_projects_loop_only_when_present() -> None:
    without_refs = _make_request()
    _, user_without = render_estimation_prompt(without_refs, version="v1")
    assert "<reference_projects>" not in user_without

    with_refs = EstimationRequest(
        description="Build a customer portal with SSO, billing, and usage analytics.",
        project_type=ProjectType.WEB_SAAS,
        detail_level=DetailLevel.MEDIUM,
        output_format=OutputFormat.PHASES_TABLE,
        reference_projects=[
            ReferenceProject(
                name="Acme Partner Portal",
                summary="B2B portal with SAML SSO and invoice downloads.",
                actual_hours=180,
                actual_cost_eur=11250.0,
            ),
            ReferenceProject(
                name="Billing Console v2",
                summary="Stripe subscription management and usage dashboard.",
                actual_hours=140,
                actual_cost_eur=8750.0,
            ),
        ],
    )
    _, user_with = render_estimation_prompt(with_refs, version="v1")

    assert "<reference_projects>" in user_with
    assert "Acme Partner Portal" in user_with
    assert "Billing Console v2" in user_with
    assert "180h" in user_with


def test_loader_logs_prompt_version_and_hash() -> None:
    req = _make_request()
    with structlog.testing.capture_logs() as cap_logs:
        render_estimation_prompt(req, version="v2")

    rendered_events = [entry for entry in cap_logs if entry.get("event") == "prompt_rendered"]
    assert len(rendered_events) == 1
    assert rendered_events[0]["prompt_version"] == "v2"
    assert len(rendered_events[0]["prompt_hash"]) == 12
