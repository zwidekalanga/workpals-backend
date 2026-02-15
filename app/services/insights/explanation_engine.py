"""Explanation Engine: generates encouraging, specific per-category narratives."""

import json
import logging
from typing import Any

from pydantic import BaseModel

from app.services.insights.base import InsightEngine
from app.services.insights.schemas import CategoryExplanation, ExplanationResult

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are a supportive career advisor. Given match scores between a CV and job description, \
generate an encouraging but honest narrative for each scoring category.

For each category:
- Explain WHY the candidate scored as they did
- Highlight specific strengths from the evidence
- Provide one actionable improvement hint
- Be specific, not generic — reference actual skills and experience"""

_TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "explain_scores",
        "description": "Generate per-category score explanations with highlights",
        "parameters": {
            "type": "object",
            "properties": {
                "explanations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "category": {"type": "string"},
                            "score": {"type": "number"},
                            "narrative": {"type": "string"},
                            "highlights": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "improvement_hint": {"type": "string"},
                        },
                        "required": [
                            "category",
                            "score",
                            "narrative",
                            "highlights",
                            "improvement_hint",
                        ],
                    },
                },
                "overall_narrative": {"type": "string"},
            },
            "required": ["explanations", "overall_narrative"],
        },
    },
}


class ExplanationEngine(InsightEngine):
    """Generate per-category score explanations."""

    @property
    def _system_prompt(self) -> str:
        return _SYSTEM_PROMPT

    @property
    def _tool_definition(self) -> dict[str, Any]:
        return _TOOL_DEFINITION

    def _build_user_prompt(self, context: dict[str, Any]) -> str:
        scores = context.get("scores", {})
        evidence = context.get("evidence", [])
        jd_summary = context.get("jd_summary", "")

        evidence_text = json.dumps(evidence[:15], indent=2)[:3000]

        return (
            f"Match scores: {json.dumps(scores)}\n\n"
            f"Job summary: {jd_summary[:500]}\n\n"
            f"Evidence:\n{evidence_text}\n\n"
            "Generate an encouraging explanation for each category."
        )

    def _parse_tool_result(self, arguments: dict[str, Any]) -> BaseModel:
        explanations = [CategoryExplanation(**e) for e in arguments.get("explanations", [])]
        return ExplanationResult(
            explanations=explanations,
            overall_narrative=arguments.get("overall_narrative", ""),
        )

    def _rule_based_fallback(self, context: dict[str, Any]) -> BaseModel:
        scores = context.get("scores", {})
        categories = ["skills", "experience", "seniority", "industry"]
        explanations = []

        for cat in categories:
            score = scores.get(cat, 50)
            if score >= 80:
                tone = "strong alignment"
                hint = "Continue building on these strengths."
            elif score >= 60:
                tone = "good alignment with room to grow"
                hint = "Consider highlighting more relevant examples in this area."
            elif score >= 40:
                tone = "partial alignment"
                hint = "Focus on bridging gaps through targeted experience or training."
            else:
                tone = "an area for development"
                hint = "Consider gaining experience or certifications in this area."

            explanations.append(
                CategoryExplanation(
                    category=cat,
                    score=score,
                    narrative=f"Your {cat} score of {score:.0f}% shows {tone}.",
                    highlights=[],
                    improvement_hint=hint,
                )
            )

        overall = scores.get("overall", 50)
        return ExplanationResult(
            explanations=explanations,
            overall_narrative=f"Overall match score: {overall:.0f}%. "
            "Review each category for detailed insights.",
        )
