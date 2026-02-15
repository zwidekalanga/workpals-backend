"""LLM-enhanced evidence refinement and summary generation."""

import logging

from app.core.llm import LLMClient, Models
from app.services.scoring.schemas import EvidenceItem, MatchScores

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are an expert recruiter assistant. Given a match score report between a CV and a job description, \
your task is to:
1. Rate each evidence item's strength as "strong", "moderate", or "weak"
2. Generate a concise 2-3 sentence summary of the overall match

Be objective and specific. Focus on the most important factors."""

_EVIDENCE_TOOL = {
    "type": "function",
    "function": {
        "name": "refine_evidence",
        "description": "Refine evidence items and generate a match summary",
        "parameters": {
            "type": "object",
            "properties": {
                "evidence": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "index": {"type": "integer"},
                            "strength": {
                                "type": "string",
                                "enum": ["strong", "moderate", "weak"],
                            },
                        },
                        "required": ["index", "strength"],
                    },
                },
                "summary": {
                    "type": "string",
                    "description": "2-3 sentence overall match assessment",
                },
            },
            "required": ["evidence", "summary"],
        },
    },
}


class EvidenceExtractor:
    """Refine evidence quality and generate summaries using LLM."""

    def __init__(self, llm_client: LLMClient):
        self._llm_client = llm_client

    async def refine(
        self,
        scores: MatchScores,
        evidence: list[EvidenceItem],
    ) -> tuple[list[EvidenceItem], str]:
        """Refine evidence strengths and generate summary.

        Returns (refined_evidence, summary). Falls back to rule-based on LLM failure.
        """
        try:
            return await self._llm_refine(scores, evidence)
        except Exception:
            logger.warning(
                "LLM evidence refinement failed, using rule-based fallback", exc_info=True
            )
            return self._rule_based_fallback(scores, evidence)

    async def _llm_refine(
        self,
        scores: MatchScores,
        evidence: list[EvidenceItem],
    ) -> tuple[list[EvidenceItem], str]:
        """Use LLM to refine evidence and generate summary."""
        # Build context for LLM
        evidence_text = "\n".join(
            f"[{i}] category={e.category} claim={e.claim} "
            f"cv_excerpt={e.cv_excerpt[:100]} jd_excerpt={e.jd_excerpt[:100]}"
            for i, e in enumerate(evidence)
        )

        user_prompt = (
            f"Overall score: {scores.overall}/100\n"
            f"Skills: {scores.skills}, Experience: {scores.experience}, "
            f"Seniority: {scores.seniority}, Industry: {scores.industry}\n\n"
            f"Evidence items:\n{evidence_text}"
        )

        result = await self._llm_client.call_with_tools(
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            tools=[_EVIDENCE_TOOL],
            model=Models.FLASH,
            tool_choice={"type": "function", "function": {"name": "refine_evidence"}},
        )

        args = result["arguments"]
        summary = args.get("summary", "")

        # Apply LLM-refined strengths
        refined_evidence = list(evidence)
        for refinement in args.get("evidence", []):
            idx = refinement.get("index", -1)
            if 0 <= idx < len(refined_evidence):
                new_strength = refinement.get("strength")
                if new_strength in ("strong", "moderate", "weak"):
                    refined_evidence[idx] = refined_evidence[idx].model_copy(
                        update={"strength": new_strength}
                    )

        return refined_evidence, summary

    def _rule_based_fallback(
        self,
        scores: MatchScores,
        evidence: list[EvidenceItem],
    ) -> tuple[list[EvidenceItem], str]:
        """Generate a rule-based summary when LLM is unavailable."""
        overall = scores.overall

        if overall >= 80:
            summary = (
                f"Strong match with an overall score of {overall:.0f}/100. "
                f"The candidate's skills and experience align well with the role requirements."
            )
        elif overall >= 60:
            summary = (
                f"Moderate match with an overall score of {overall:.0f}/100. "
                f"The candidate meets many requirements but has some gaps to address."
            )
        elif overall >= 40:
            summary = (
                f"Partial match with an overall score of {overall:.0f}/100. "
                f"The candidate has relevant experience but significant gaps in key areas."
            )
        else:
            summary = (
                f"Low match with an overall score of {overall:.0f}/100. "
                f"The candidate's profile does not closely align with the role requirements."
            )

        return evidence, summary
