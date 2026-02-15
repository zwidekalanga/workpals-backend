"""LLM-driven skill inference — works across all professions.

Instead of a hardcoded inference graph, uses a single cheap LLM call
to determine which missing skills can be inferred from the candidate's
existing skills and experience context.
"""

import logging
from typing import Any

from pydantic import BaseModel

from app.core.llm import LLMClient, Models

logger = logging.getLogger(__name__)


class SkillInference(BaseModel):
    """A single inferred skill relationship."""

    missing_skill: str
    inferred_from: str
    confidence: float  # 0.0 - 1.0
    reasoning: str


_SYSTEM_PROMPT = """\
You are assessing whether a candidate's existing skills can be reasonably \
inferred to cover skills they haven't explicitly listed.

Consider:
- Professional ecosystem relationships (e.g. a MySQL expert likely knows SQL)
- Superset/subset relationships (e.g. TypeScript implies JavaScript)
- Tool-category relationships (e.g. CircleCI implies CI/CD knowledge)
- Domain knowledge chains (e.g. IEP Compliance implies Special Ed knowledge)
- Certification/qualification implications

Be conservative with confidence. Only infer when the relationship is strong \
and widely accepted in the profession. Don't guess."""

_TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "report_inferences",
        "description": "Report which missing JD skills can be inferred from CV skills",
        "parameters": {
            "type": "object",
            "properties": {
                "inferences": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "missing_skill": {"type": "string"},
                            "inferred_from": {"type": "string"},
                            "confidence": {
                                "type": "number",
                                "description": "0.0-1.0",
                            },
                            "reasoning": {
                                "type": "string",
                                "description": "Brief reason",
                            },
                        },
                        "required": [
                            "missing_skill",
                            "inferred_from",
                            "confidence",
                            "reasoning",
                        ],
                    },
                },
            },
            "required": ["inferences"],
        },
    },
}


class SkillInferrer:
    """LLM-driven skill inference — works across all professions."""

    def __init__(self, llm_client: LLMClient):
        self._llm_client = llm_client

    async def infer(
        self,
        jd_title: str,
        missing_skills: list[str],
        cv_skills: list[str],
        cv_experience_summary: str,
    ) -> list[SkillInference]:
        """Ask LLM which missing skills can be inferred from existing CV.

        Uses cheap model (Gemini Flash Lite) — fast, low cost.
        Falls back to empty list on failure (no inferences = safe default).
        """
        if not missing_skills or not cv_skills:
            return []

        user_prompt = (
            f"Role: {jd_title}\n\n"
            f"Missing JD skills: {', '.join(missing_skills)}\n\n"
            f"Candidate's skills: {', '.join(cv_skills)}\n\n"
            f"Candidate's experience: {cv_experience_summary}\n\n"
            "Which missing skills can be reasonably inferred from the "
            "candidate's existing skills and experience?"
        )

        try:
            result = await self._llm_client.call_with_tools(
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                tools=[_TOOL_DEFINITION],
                model=Models.LITE,
                tool_choice={
                    "type": "function",
                    "function": {"name": "report_inferences"},
                },
            )

            inferences = []
            for item in result["arguments"].get("inferences", []):
                conf = float(item.get("confidence", 0))
                conf = max(0.0, min(1.0, conf))
                inferences.append(
                    SkillInference(
                        missing_skill=item["missing_skill"],
                        inferred_from=item["inferred_from"],
                        confidence=conf,
                        reasoning=item.get("reasoning", ""),
                    )
                )

            logger.info(
                "Skill inference: %d inferences from %d missing skills",
                len(inferences),
                len(missing_skills),
            )
            return inferences

        except Exception:
            logger.warning(
                "Skill inference failed, falling back to no inferences",
                exc_info=True,
            )
            return []
