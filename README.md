# Project Estimator — Software Estimation CAG Service

FastAPI-based software project estimation service using Cache Augmented Generation (CAG), a unified LiteLLM wrapper, Redis exact-match caching, Server-Sent Events (SSE) streaming, and a Streamlit UI.

## Key Features

- **LiteLLM Wrapper (`Router`)**: supports a primary model (`PRIMARY_MODEL`) with automatic fallback (`FALLBACK_MODEL`), retries, timeouts, cost tracking (`cost_usd`), and structured logging (`structlog`).
- **Redis Exact-Match Cache**: avoids recomputing identical estimations using deterministic `estimation:<sha256>` keys and degrades gracefully when Redis is unavailable.
- **SSE Streaming**: `POST /api/v1/estimate/stream` endpoint that emits `token`, `done`, and `error` events in real time.
- **HTML Demo + Streamlit UI**: static test page at `/static/sse_demo.html` and a Streamlit chat client consuming the SSE stream over HTTP.

## Interactive Documentation

Once the service is running, open:

- **Swagger UI:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc:** [http://localhost:8000/redoc](http://localhost:8000/redoc)
- **SSE Demo:** [http://localhost:8000/static/sse_demo.html](http://localhost:8000/static/sse_demo.html)

## Running the Full Stack with Docker

```bash
docker compose up --build
# API at http://localhost:8000 and Redis at redis://localhost:6379
```

## Testing the SSE Endpoint

Open [http://localhost:8000/static/sse_demo.html](http://localhost:8000/static/sse_demo.html) in your browser, or run from the CLI:

```bash
curl -N -X POST http://localhost:8000/api/v1/estimate/stream \
  -H "Content-Type: application/json" \
  -d '{"transcription": "We need a small CRM with auth, contacts and roles. MVP six weeks."}'
```

## Verifying the Redis Cache

```bash
# Run the same request twice: the second response returns cache_hit: true
curl -s http://localhost:8000/api/v1/estimate \
  -H "Content-Type: application/json" \
  -d '{"transcription": "We need a small CRM with auth, contacts and roles. MVP six weeks."}'

# Inspect stored keys in Redis
docker compose exec redis redis-cli KEYS "estimation:*"
```

## Running Locally (without Docker for the API)

```bash
uv sync
uv run uvicorn app.main:app --reload
```

### Streamlit

Streamlit runs outside Docker and consumes the SSE endpoint over HTTP (reading `ESTIMATOR_API_BASE_URL` from `.env`, defaulting to `http://localhost:8000`):

```bash
uv run streamlit run streamlit_app.py
# Open http://localhost:8501
```

## Tests and Linter

```bash
uv run python -m pytest -v
uv run ruff check .
```
