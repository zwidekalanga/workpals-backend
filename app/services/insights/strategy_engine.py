"""Strategy Engine: generates quick wins and long-term career strategies."""

import json
import logging
from typing import Any

from pydantic import BaseModel

from app.services.insights.base import InsightEngine
from app.services.insights.schemas import CareerStrategy, StrategyItem

logger = logging.getLogger(__name__)

_GUARANTEE_PHRASES = [
    "guaranteed",
    "will definitely",
    "100% chance",
    "certain to get",
    "promise you",
]

_SYSTEM_PROMPT = """\
You are a career strategist. Given match analysis results, create an actionable \
career strategy with quick wins (achievable in days/weeks) and long-term actions \
(months).

RULES:
- Be specific and actionable — not generic advice
- Never make guarantees about outcomes
- Base recommendations on actual gaps identified in the analysis
- Categorize by effort level (low/medium/high) and impact"""

_TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "build_strategy",
        "description": "Create quick-win and long-term career strategies",
        "parameters": {
            "type": "object",
            "properties": {
                "quick_wins": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "action": {"type": "string"},
                            "impact": {"type": "string"},
                            "effort": {"type": "string"},
                            "category": {"type": "string"},
                            "rationale": {"type": "string"},
                            "timeline": {"type": "string"},
                        },
                        "required": [
                            "action",
                            "impact",
                            "effort",
                            "category",
                            "rationale",
                            "timeline",
                        ],
                    },
                },
                "long_term": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "action": {"type": "string"},
                            "impact": {"type": "string"},
                            "effort": {"type": "string"},
                            "category": {"type": "string"},
                            "rationale": {"type": "string"},
                            "timeline": {"type": "string"},
                        },
                        "required": [
                            "action",
                            "impact",
                            "effort",
                            "category",
                            "rationale",
                            "timeline",
                        ],
                    },
                },
                "guardrail_notes": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": ["quick_wins", "long_term", "guardrail_notes"],
        },
    },
}


class StrategyEngine(InsightEngine):
    """Generate career strategy recommendations."""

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
        readiness = context.get("readiness_summary", {})

        evidence_text = json.dumps(evidence[:10], indent=2)[:2000]
        readiness_text = json.dumps(readiness, indent=2)[:1000]

        return (
            f"Match scores: {json.dumps(scores)}\n\n"
            f"Job summary: {jd_summary[:500]}\n\n"
            f"Evidence:\n{evidence_text}\n\n"
            f"Readiness assessment:\n{readiness_text}\n\n"
            "Build a strategy with quick wins and long-term actions."
        )

    def _parse_tool_result(self, arguments: dict[str, Any]) -> BaseModel:
        quick_wins = [StrategyItem(**s) for s in arguments.get("quick_wins", [])]
        long_term = [StrategyItem(**s) for s in arguments.get("long_term", [])]
        notes = list(arguments.get("guardrail_notes", []))

        # Filter items with guarantee language
        def _has_guarantees(item: StrategyItem) -> bool:
            text = f"{item.action} {item.rationale}".lower()
            return any(phrase in text for phrase in _GUARANTEE_PHRASES)

        filtered_qw = []
        for item in quick_wins:
            if _has_guarantees(item):
                notes.append(f"Filtered quick win: '{item.action}' — guarantee language")
            else:
                filtered_qw.append(item)

        filtered_lt = []
        for item in long_term:
            if _has_guarantees(item):
                notes.append(f"Filtered long-term: '{item.action}' — guarantee language")
            else:
                filtered_lt.append(item)

        return CareerStrategy(
            quick_wins=filtered_qw,
            long_term=filtered_lt,
            guardrail_notes=notes,
        )

    def _rule_based_fallback(self, context: dict[str, Any]) -> BaseModel:
        scores = context.get("scores", {})
        quick_wins = []
        long_term = []

        if scores.get("skills", 50) < 70:
            quick_wins.append(
                StrategyItem(
                    action="Add missing technical skills to CV with concrete examples",
                    impact="high",
                    effort="low",
                    category="skills",
                    rationale=f"Skills score is {scores.get('skills', 50):.0f}%",
                    timeline="1-2 days",
                )
            )

        if scores.get("experience", 50) < 70:
            quick_wins.append(
                StrategyItem(
                    action="Quantify achievements in experience section with metrics",
                    impact="medium",
                    effort="low",
                    category="experience",
                    rationale=f"Experience score is {scores.get('experience', 50):.0f}%",
                    timeline="1-2 days",
                )
            )

        if scores.get("seniority", 50) < 60:
            long_term.append(
                StrategyItem(
                    action="Seek leadership opportunities or mentoring roles",
                    impact="high",
                    effort="high",
                    category="seniority",
                    rationale=f"Seniority score is {scores.get('seniority', 50):.0f}%",
                    timeline="3-6 months",
                )
            )

        if scores.get("industry", 50) < 60:
            long_term.append(
                StrategyItem(
                    action="Build industry-specific knowledge through projects or courses",
                    impact="medium",
                    effort="medium",
                    category="industry",
                    rationale=f"Industry score is {scores.get('industry', 50):.0f}%",
                    timeline="1-3 months",
                )
            )

        if not quick_wins:
            quick_wins.append(
                StrategyItem(
                    action="Tailor CV summary to match job description keywords",
                    impact="medium",
                    effort="low",
                    category="general",
                    rationale="General CV optimization",
                    timeline="1 day",
                )
            )

        return CareerStrategy(
            quick_wins=quick_wins,
            long_term=long_term,
            guardrail_notes=["Rule-based fallback: LLM unavailable"],
        )
