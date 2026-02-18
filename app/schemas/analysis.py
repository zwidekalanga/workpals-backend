from typing import Any, Literal

from pydantic import BaseModel


class AnalysisRequest(BaseModel):
    cv_upload_id: str
    jd_upload_id: str
    insight_strategy: Literal["linear", "parallel"] | None = None  # Default: "linear"


class AnalysisResponse(BaseModel):
    pipeline_run_id: str
    short_id: str
    status: str


class PipelineEventResponse(BaseModel):
    id: str
    stage: str
    status: str
    error: str | None = None
    metadata: dict = {}
    created_at: str


class AnalysisStatusResponse(BaseModel):
    pipeline_run_id: str
    short_id: str
    status: str
    events: list[PipelineEventResponse]
    error: str | None = None


class MatchReportResponse(BaseModel):
    pipeline_run_id: str
    overall_score: float
    scores: dict[str, Any]
    evidence: list[dict[str, Any]]
    fix_patches: dict[str, Any] | None = None
    explanations: dict[str, Any] | None = None
    readiness_summary: dict[str, Any] | None = None
    career_strategy: dict[str, Any] | None = None
    hiring_questions: dict[str, Any] | None = None
    applied_patches: list[int] = []
    clarification_questions: list[dict[str, Any]] = []
    clarification_answers: list[dict[str, Any]] | None = None
    pre_clarification_scores: dict[str, Any] | None = None
    fit_assessment: dict[str, Any] | None = None
    created_at: str


class ReportSummaryResponse(BaseModel):
    pipeline_run_id: str
    short_id: str
    status: str
    overall_score: float | None = None
    cv_file_name: str
    jd_file_name: str
    created_at: str


class ApplyFixRequest(BaseModel):
    patch_index: int


class ClarificationAnswerInput(BaseModel):
    skill: str
    selected_option: int
    proficiency: str
    score_weight: float
    free_text: str | None = None


class ClarifyRequest(BaseModel):
    answers: list[ClarificationAnswerInput]
