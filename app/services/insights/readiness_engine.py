"""Readiness Engine: assesses candidate readiness with strengths and gaps."""

import json
import logging
from typing import Any

from pydantic import BaseModel

from app.services.insights.base import InsightEngine
from app.services.insights.schemas import ReadinessLevel, ReadinessSummary

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are a career readiness assessor. Given match scores, evidence, and CV structure, \
determine how ready the candidate is to apply for this role.

Assess:
- "ready": Strong match, can apply immediately
- "almost_ready": Good match, minor gaps to address
- "needs_work": Significant gaps requiring preparation

List concrete strengths and gaps. Estimate realistic preparation time."""

_TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "assess_readiness",
        "description": "Assess candidate readiness for the role",
        "parameters": {
            "type": "object",
            "properties": {
                "readiness": {
                    "type": "object",
                    "properties": {
                        "level": {
                            "type": "string",
                            "enum": ["ready", "almost_ready", "needs_work"],
                        },
                        "confidence": {"type": "number"},
                    },
                    "required": ["level", "confidence"],
                },
                "overall_narrative": {"type": "string"},
                "strengths": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "gaps": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "estimated_preparation_time": {"type": "string"},
            },
            "required": [
                "readiness",
                "overall_narrative",
                "strengths",
                "gaps",
                "estimated_preparation_time",
            ],
        },
    },
}


class ReadinessEngine(InsightEngine):
    """Assess candidate readiness for a role."""

    @property
    def _system_prompt(self) -> str:
        return _SYSTEM_PROMPT

    @property
    def _tool_definition(self) -> dict[str, Any]:
        return _TOOL_DEFINITION

    def _build_user_prompt(self, context: dict[str, Any]) -> str:
        scores = context.get("scores", {})
        evidence = context.get("evidence", [])
        cv_structure = context.get("cv_structure", {})
        jd_summary = context.get("jd_summary", "")

        evidence_text = json.dumps(evidence[:10], indent=2)[:2000]
        cv_text = json.dumps(cv_structure.get("skills", []), indent=2)[:1000]

        return (
            f"Match scores: {json.dumps(scores)}\n\n"
            f"Job summary: {jd_summary[:500]}\n\n"
            f"Evidence:\n{evidence_text}\n\n"
            f"CV skills:\n{cv_text}\n\n"
            "Assess readiness to apply for this role."
        )

    def _parse_tool_result(self, arguments: dict[str, Any]) -> BaseModel:
        readiness_data = arguments.get("readiness", {})
        return ReadinessSummary(
            readiness=ReadinessLevel(**readiness_data),
            overall_narrative=arguments.get("overall_narrative", ""),
            strengths=arguments.get("strengths", []),
            gaps=arguments.get("gaps", []),
            estimated_preparation_time=arguments.get("estimated_preparation_time", "Unknown"),
        )

    def _rule_based_fallback(self, context: dict[str, Any]) -> BaseModel:
        scores = context.get("scores", {})
        overall = scores.get("overall", 50)

        if overall >= 75:
            level = "ready"
            confidence = 0.8
            narrative = (
                f"With an overall score of {overall:.0f}%, you are well-positioned "
                "to apply for this role."
            )
            prep_time = "Ready to apply now"
        elif overall >= 55:
            level = "almost_ready"
            confidence = 0.7
            narrative = (
                f"With an overall score of {overall:.0f}%, you are close to being "
                "a strong candidate with some areas to strengthen."
            )
            prep_time = "1-2 weeks of targeted preparation"
        else:
            level = "needs_work"
            confidence = 0.6
            narrative = (
                f"With an overall score of {overall:.0f}%, there are meaningful gaps "
                "to address before applying."
            )
            prep_time = "1-3 months of focused development"

        strengths = []
        gaps = []
        for cat in ["skills", "experience", "seniority", "industry"]:
            score = scores.get(cat, 50)
            if score >= 70:
                strengths.append(f"Strong {cat} alignment ({score:.0f}%)")
            elif score < 50:
                gaps.append(f"{cat.capitalize()} needs improvement ({score:.0f}%)")

        return ReadinessSummary(
            readiness=ReadinessLevel(level=level, confidence=confidence),
            overall_narrative=narrative,
            strengths=strengths or ["General relevant background"],
            gaps=gaps or ["No critical gaps identified"],
            estimated_preparation_time=prep_time,
        )
