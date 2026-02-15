"""Pydantic schemas for all insight engines."""

from typing import Literal

from pydantic import BaseModel, Field

# --- Patch Engine ---


class FixPatch(BaseModel):
    section: str
    section_label: str
    original: str
    patched: str
    rationale: str
    diff_summary: str
    role_index: int | None = None
    weakness_type: str | None = (
        None  # "duty_listing", "generic_filler", "passive_voice", "no_outcome", "no_metric"
    )


class FixPatchResult(BaseModel):
    patches: list[FixPatch]
    guardrail_notes: list[str] = Field(default_factory=list)


# --- Explanation Engine ---


class CategoryExplanation(BaseModel):
    category: str
    score: float
    narrative: str
    highlights: list[str]
    improvement_hint: str


class ExplanationResult(BaseModel):
    explanations: list[CategoryExplanation]
    overall_narrative: str


# --- Readiness Engine ---


class ReadinessLevel(BaseModel):
    level: Literal["ready", "almost_ready", "needs_work"]
    confidence: float = Field(ge=0.0, le=1.0)


class ReadinessSummary(BaseModel):
    readiness: ReadinessLevel
    overall_narrative: str
    strengths: list[str]
    gaps: list[str]
    estimated_preparation_time: str


# --- Strategy Engine ---


class StrategyItem(BaseModel):
    action: str
    impact: str
    effort: str
    category: str
    rationale: str
    timeline: str


class CareerStrategy(BaseModel):
    quick_wins: list[StrategyItem]
    long_term: list[StrategyItem]
    guardrail_notes: list[str] = Field(default_factory=list)


# --- Questions Engine ---


class HiringQuestion(BaseModel):
    question: str
    category: str
    why_asked: str
    preparation_notes: str
    sample_answer_outline: str


class HiringQuestionsResult(BaseModel):
    questions: list[HiringQuestion]


# --- Clarification Engine ---


class ClarificationOption(BaseModel):
    label: str  # "Yes — I've written Dockerfiles and docker-compose configs"
    proficiency: str  # "expert", "proficient", "familiar", "none"
    score_weight: float  # 1.0, 0.7, 0.4, 0.0


class ClarificationQuestion(BaseModel):
    skill: str  # "Docker"
    question_type: str  # "inference", "direct", "learning"
    question_text: str
    context: str  # Why we're asking
    inference_source: str | None = None  # "Docker Swarm at JUMO.WORLD"
    tier: str  # "primary", "core", "supporting", "tooling"
    options: list[ClarificationOption]


class ClarificationResult(BaseModel):
    questions: list[ClarificationQuestion]


class ClarificationAnswer(BaseModel):
    skill: str
    selected_option: int  # Index into options
    proficiency: str  # From selected option
    score_weight: float  # From selected option
    free_text: str | None = None


class FitAssessment(BaseModel):
    tier: str  # "strong_fit", "good_fit_with_gaps", "adjacent_fit", "weak_fit"
    summary: str
    confirmed_skills: list[str] = Field(default_factory=list)
    confirmed_gaps: list[str] = Field(default_factory=list)
    partial_skills: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
