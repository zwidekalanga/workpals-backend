from typing import Literal

from pydantic import BaseModel, Field


class DetectedSection(BaseModel):
    name: str
    content: str
    confidence: float = Field(ge=0.0, le=1.0)
    detection_method: Literal["rule_based", "llm"]


class SkillEntry(BaseModel):
    name: str
    category: str
    required: bool
    source_section: str = ""
    tier: str = "supporting"  # "primary", "core", "supporting", "tooling"


class ConfidenceScores(BaseModel):
    overall: float = Field(ge=0.0, le=1.0)
    sections: float = Field(ge=0.0, le=1.0)
    skills: float = Field(ge=0.0, le=1.0)
    seniority: float = Field(ge=0.0, le=1.0)
    tone: float = Field(ge=0.0, le=1.0)


class NormalizedJD(BaseModel):
    clean_text: str
    detected_sections: list[DetectedSection]
    ai_summary: str | None = None
    tone: Literal["formal", "friendly", "technical", "startup_casual"]
    tone_confidence: float = Field(ge=0.0, le=1.0)
    seniority_level: str
    seniority_confidence: float = Field(ge=0.0, le=1.0)
    skill_clusters: list[dict]
    detection_method: Literal["rule_based", "hybrid", "llm"]
    confidence_scores: ConfidenceScores
    scoring_weights: dict[str, float] | None = None  # Inferred from JD, or None for defaults
