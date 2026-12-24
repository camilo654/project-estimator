from enum import Enum

from pydantic import BaseModel, Field


class ProjectType(str, Enum):
    MOBILE_APP = "mobile_app"
    WEB_SAAS = "web_saas"
    INTERNAL_TOOL = "internal_tool"
    DATA_PIPELINE = "data_pipeline"


class DetailLevel(str, Enum):
    SUMMARY = "summary"
    MEDIUM = "medium"
    DETAILED = "detailed"


class OutputFormat(str, Enum):
    PHASES_TABLE = "phases_table"
    LINE_ITEMS = "line_items"
    NARRATIVE = "narrative"


class ReferenceProject(BaseModel):
    """Historical project used as empirical context for estimation."""

    name: str = Field(min_length=2, max_length=120)
    summary: str = Field(min_length=10, max_length=500)
    actual_hours: int = Field(gt=0)
    actual_cost_eur: float = Field(gt=0)


class EstimationRequest(BaseModel):
    """Incoming request containing structured project parameters to estimate."""

    description: str = Field(min_length=20, max_length=2000)
    project_type: ProjectType
    detail_level: DetailLevel
    output_format: OutputFormat
    reference_projects: list[ReferenceProject] | None = None


class EstimationResponse(BaseModel):
    """Response containing the generated estimation text and prompt version."""

    text: str
    prompt_version: str


class StreamEstimationRequest(BaseModel):
    """Streaming endpoint request."""

    transcription: str = Field(..., min_length=50, description="Meeting transcription text")
    model: str | None = Field(default=None, description="Override the default model")
    max_tokens: int = Field(default=4000, gt=0, le=16000)

