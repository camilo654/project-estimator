"""Streamlit form UI for the software project estimator.

Streamlit acts as an HTTP client of the FastAPI service: it validates inputs
using the shared Pydantic ``EstimationRequest`` schema, POSTs JSON to
``/api/v1/estimate``, and renders the returned estimation text.
"""

from __future__ import annotations

import os

import httpx
import streamlit as st
from dotenv import load_dotenv
from pydantic import ValidationError

from app.schemas.estimation import (
    DetailLevel,
    EstimationRequest,
    OutputFormat,
    ProjectType,
)

load_dotenv()

API_BASE_URL = os.getenv("ESTIMATOR_API_BASE_URL", "http://localhost:8000")
ESTIMATE_ENDPOINT = f"{API_BASE_URL.rstrip('/')}/api/v1/estimate"

st.set_page_config(page_title="Software Estimator", page_icon="📊")
st.title("Software Estimator")
st.caption(
    "Fill in the structured project parameters to generate a software estimation "
    "via the FastAPI service."
)


def _format_enum(value: ProjectType | DetailLevel | OutputFormat) -> str:
    return value.value.replace("_", " ").title()


with st.form("estimation_form"):
    description = st.text_area(
        "Project description",
        max_chars=2000,
        height=160,
        placeholder=(
            "Describe the project goals, key features, users, integrations, "
            "and constraints (20-2000 characters)..."
        ),
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        project_type = st.selectbox(
            "Project type",
            options=list(ProjectType),
            format_func=_format_enum,
        )
    with col2:
        detail_level = st.selectbox(
            "Detail level",
            options=list(DetailLevel),
            format_func=_format_enum,
        )
    with col3:
        output_format = st.selectbox(
            "Output format",
            options=list(OutputFormat),
            format_func=_format_enum,
        )

    submitted = st.form_submit_button("Generate estimation", type="primary")

if submitted:
    try:
        request_payload = EstimationRequest(
            description=description,
            project_type=project_type,
            detail_level=detail_level,
            output_format=output_format,
        )
    except ValidationError as exc:
        st.error(f"Invalid input: {exc.errors()[0]['msg']}")
    else:
        with st.spinner("Generating estimation..."):
            try:
                response = httpx.post(
                    ESTIMATE_ENDPOINT,
                    json=request_payload.model_dump(mode="json"),
                    timeout=httpx.Timeout(120.0, connect=10.0),
                )
                response.raise_for_status()
                data = response.json()
            except httpx.HTTPError as exc:
                st.error(f"Could not reach the estimator at `{ESTIMATE_ENDPOINT}`: {exc}")
            else:
                result = data["result"]
                if result["confidence_pct"] < 30:
                    st.warning(result["summary"])
                else:
                    st.subheader("Estimation Summary")
                    st.markdown(result["summary"])

                    m1, m2, m3 = st.columns(3)
                    m1.metric("Total cost", f"€{result['total_cost_eur']:,}")
                    m2.metric("Duration", f"{result['total_duration_weeks']} weeks")
                    m3.metric("Confidence", f"{result['confidence_pct']}%")

                    st.subheader("Phases")
                    st.dataframe(
                        result["phases"],
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "name": "Phase",
                            "duration_weeks": st.column_config.NumberColumn(
                                "Weeks", format="%d w"
                            ),
                            "cost_eur": st.column_config.NumberColumn(
                                "Cost", format="€%d"
                            ),
                            "summary": "Scope",
                        },
                    )
                st.caption(
                    f"Prompt version: `{data['prompt_version']}` · Cached: `{data['cached']}`"
                )

with st.sidebar:
    st.header("Service")
    st.code(ESTIMATE_ENDPOINT, language="text")
    primary = os.getenv("PRIMARY_MODEL", "gpt-4o-mini")
    fallback = os.getenv("FALLBACK_MODEL", "claude-haiku-4-5-20251001")
    st.markdown(f"**Primary model:** `{primary}`")
    st.markdown(f"**Fallback model:** `{fallback}`")
    st.markdown(f"**Cache TTL:** `{os.getenv('CACHE_TTL', '86400')}s`")
