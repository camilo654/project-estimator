"""Versioned Jinja2 prompt loader for estimation prompts."""

from __future__ import annotations

import hashlib
from pathlib import Path

import structlog
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from app.schemas.estimation import EstimationRequest

log = structlog.get_logger()

PROMPTS_ROOT = Path(__file__).resolve().parent / "estimation"


def _create_env(version_dir: Path) -> Environment:
    """Create a strict Jinja2 environment scoped to a specific prompt version directory."""
    return Environment(
        loader=FileSystemLoader(str(version_dir)),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        autoescape=False,
    )


def render_estimation_prompt(
    request: EstimationRequest,
    version: str = "v1",
) -> tuple[str, str]:
    """Render ``(system, user)`` prompt strings for the given request and prompt version."""
    version_dir = PROMPTS_ROOT / version
    if not version_dir.is_dir():
        raise FileNotFoundError(f"Prompt version directory not found: {version_dir}")

    env = _create_env(version_dir)
    context = {
        "description": request.description,
        "project_type": request.project_type.value,
        "detail_level": request.detail_level.value,
        "output_format": request.output_format.value,
        "reference_projects": (
            [project.model_dump() for project in request.reference_projects]
            if request.reference_projects
            else None
        ),
    }

    system_prompt = env.get_template("system.j2").render(**context).strip()
    user_prompt = env.get_template("user.j2").render(**context).strip()

    prompt_hash = hashlib.sha256(
        f"{system_prompt}\n---\n{user_prompt}".encode()
    ).hexdigest()[:12]
    log.info("prompt_rendered", prompt_version=version, prompt_hash=prompt_hash)

    return system_prompt, user_prompt
