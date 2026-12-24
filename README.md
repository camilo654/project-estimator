# Project Estimator — Software Estimation CAG Service

FastAPI-based software project estimation service using Cache Augmented Generation (CAG), versioned Jinja2 prompt templates (`v1` / `v2`), a unified LiteLLM wrapper, Redis exact-match caching, Server-Sent Events (SSE) streaming, and a Streamlit form UI.

## Key Features

- **Typed Request & Versioned Prompts (`v1` / `v2`)**: `POST /api/v1/estimate` accepts a structured `EstimationRequest` (`description`, `project_type`, `detail_level`, `output_format`, and optional `reference_projects`), renders `(system, user)` Jinja2 templates (`?prompt_version=v1|v2`), and logs a `prompt_rendered` hash via `structlog`.
- **LiteLLM Wrapper (`Router`)**: primary model (`PRIMARY_MODEL`) with automatic fallback (`FALLBACK_MODEL`), retries, timeouts, and cost tracking.
- **Redis Exact-Match Cache**: deterministic `estimation:<sha256>` keys with graceful fallback when Redis is unavailable.
- **Streamlit Form UI**: `st.form` client validating inputs with `EstimationRequest` and posting JSON to `POST /api/v1/estimate`.
- **SSE Streaming**: `POST /api/v1/estimate/stream` endpoint emitting `token`, `done`, and `error` events (plus `/static/sse_demo.html`).

## Running Locally

```bash
# 1. Install dependencies
uv sync

# 2. Start the FastAPI service
uv run uvicorn app.main:app --reload
# API & Swagger UI at http://localhost:8000/docs

# 3. Start the Streamlit form UI (in another terminal)
uv run streamlit run streamlit_app.py
# Open http://localhost:8501
```

Or run the full stack with Docker:

```bash
docker compose up --build
```

## Quick API Check

```bash
curl -s "http://localhost:8000/api/v1/estimate?prompt_version=v1" \
  -H "Content-Type: application/json" \
  -d '{
    "description": "Internal web platform with SSO authentication, role permissions, and reporting dashboard.",
    "project_type": "internal_tool",
    "detail_level": "medium",
    "output_format": "phases_table"
  }'
```

## Tests and Linter

```bash
uv run python -m pytest -v
uv run ruff check .
```
