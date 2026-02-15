from typing import Literal

from pydantic import BaseModel, Field


class MatchScores(BaseModel):
    overall: float = Field(ge=0.0, le=100.0)
    skills: float = Field(ge=0.0, le=100.0)
    experience: float = Field(ge=0.0, le=100.0)
    seniority: float = Field(ge=0.0, le=100.0)
    industry: float = Field(ge=0.0, le=100.0)


class EvidenceItem(BaseModel):
    category: str  # "skills", "experience", "seniority", "industry"
    claim: str
    cv_excerpt: str
    jd_excerpt: str
    strength: Literal["strong", "moderate", "weak"]
    score_contribution: float


class MatchReport(BaseModel):
    scores: MatchScores
    evidence: list[EvidenceItem]
    summary: str
