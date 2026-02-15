"""JD Normalization service orchestrator.

Coordinates the rule-based pipeline, confidence scoring, LLM fallback,
cache, and storage into a single normalize() call.
"""

import logging
from typing import Any, Literal, cast

from app.core.cache import LLMCache
from app.core.llm import LLMClient, Models
from app.services.normalization.cleaner import JDCleaner
from app.services.normalization.confidence import ConfidenceScorer
from app.services.normalization.llm_fallback import (
    llm_detect_sections,
    llm_detect_seniority,
    llm_extract_skills,
    llm_generate_summary,
)
from app.services.normalization.schemas import NormalizedJD
from app.services.normalization.section_detector import SectionDetector
from app.services.normalization.seniority_detector import SeniorityDetector
from app.services.normalization.skill_extractor import SkillExtractor
from app.services.normalization.tone_detector import ToneDetector

logger = logging.getLogger(__name__)


class NormalizationService:
    """Full JD normalization pipeline: clean → detect → score → (LLM fallback) → summarize."""

    def __init__(
        self,
        supabase: Any,
        llm_client: LLMClient,
        llm_cache: LLMCache | None = None,
    ):
        self._supabase = supabase
        self._llm_client = llm_client
        self._cache = llm_cache
        self._cleaner = JDCleaner()
        self._section_detector = SectionDetector()
        self._tone_detector = ToneDetector()
        self._seniority_detector = SeniorityDetector()
        self._skill_extractor = SkillExtractor()
        self._confidence_scorer = ConfidenceScorer()

    async def normalize(
        self, parsed_document_id: str, pipeline_run_id: str | None = None
    ) -> NormalizedJD:
        """Run the full normalization pipeline."""
        # 1. Fetch extracted text
        response = (
            await self._supabase.table("parsed_documents")
            .select("extracted_text")
            .eq("id", parsed_document_id)
            .execute()
        )
        if not response.data:
            raise ValueError(f"Parsed document {parsed_document_id} not found")

        raw_text = response.data[0]["extracted_text"]

        # 2. Check cache
        if self._cache:
            cached = await self._cache.get(raw_text, "jd_normalization")
            if cached:
                logger.info("Cache hit for parsed_document=%s", parsed_document_id)
                result = NormalizedJD(**cached)
                await self._store_result(
                    result, parsed_document_id, pipeline_run_id, cache_hit=True
                )
                return result

        # 3. Clean text
        clean_text = self._cleaner.clean(raw_text)

        # 4. Rule-based detection
        sections = self._section_detector.detect(clean_text)
        tone, tone_confidence = self._tone_detector.detect(clean_text)
        seniority, seniority_confidence = self._seniority_detector.detect(clean_text)
        skills = self._skill_extractor.extract(clean_text, sections)

        # 5. Score confidence
        scores = self._confidence_scorer.score(
            sections, skills, seniority_confidence, tone_confidence
        )
        needs_llm = self._confidence_scorer.needs_llm_fallback(scores)
        detection_method = "rule_based"

        # 6. LLM fallback for low-confidence components
        model_used = None

        if needs_llm.get("all") or needs_llm.get("full_reanalysis"):
            # Full LLM re-analysis
            llm_sections = await llm_detect_sections(clean_text, self._llm_client)
            if llm_sections:
                sections = llm_sections
            llm_skills = await llm_extract_skills(clean_text, self._llm_client)
            if llm_skills:
                skills = llm_skills
            llm_seniority, llm_seniority_conf = await llm_detect_seniority(
                clean_text, self._llm_client
            )
            seniority = llm_seniority
            seniority_confidence = llm_seniority_conf
            detection_method = "llm"
            model_used = "google/gemini-2.5-flash-lite"
        else:
            if needs_llm.get("sections"):
                llm_sections = await llm_detect_sections(clean_text, self._llm_client)
                if llm_sections:
                    sections = llm_sections
                detection_method = "hybrid"
                model_used = "google/gemini-2.5-flash-lite"

            if needs_llm.get("skills"):
                llm_skills = await llm_extract_skills(clean_text, self._llm_client)
                if llm_skills:
                    skills = llm_skills
                detection_method = "hybrid"
                model_used = "google/gemini-2.5-flash-lite"

            if needs_llm.get("seniority"):
                llm_seniority, llm_seniority_conf = await llm_detect_seniority(
                    clean_text, self._llm_client
                )
                seniority = llm_seniority
                seniority_confidence = llm_seniority_conf
                detection_method = "hybrid"
                model_used = "google/gemini-2.5-flash-lite"

        # 7. Re-score after LLM fallback
        if detection_method != "rule_based":
            scores = self._confidence_scorer.score(
                sections, skills, seniority_confidence, tone_confidence
            )

        # 8. Generate AI summary (always — this is the core value)
        ai_summary = await llm_generate_summary(clean_text, sections, self._llm_client)
        if not model_used:
            model_used = "google/gemini-2.5-pro"

        # 9. Infer scoring weights from JD analysis
        scoring_weights = await self._infer_scoring_weights(clean_text, sections, seniority)

        # 10. Build skill clusters
        skill_clusters = self._build_skill_clusters(skills)

        # 11. Build result
        result = NormalizedJD(
            clean_text=clean_text,
            detected_sections=sections,
            ai_summary=ai_summary,
            tone=cast("Literal['formal', 'friendly', 'technical', 'startup_casual']", tone),
            tone_confidence=tone_confidence,
            seniority_level=seniority,
            seniority_confidence=seniority_confidence,
            skill_clusters=skill_clusters,
            detection_method=detection_method,
            confidence_scores=scores,
            scoring_weights=scoring_weights,
        )

        # 12. Store in DB
        await self._store_result(result, parsed_document_id, pipeline_run_id, model_used=model_used)

        # 13. Cache for future hits
        if self._cache:
            await self._cache.put(raw_text, "jd_normalization", result.model_dump(), model_used)

        return result

    async def _infer_scoring_weights(
        self,
        clean_text: str,
        sections: list,
        seniority_level: str,
    ) -> dict[str, float] | None:
        """Infer scoring weights from JD analysis via LLM.

        Returns a dict with keys: skills, experience, seniority, industry
        (all ≥ 0.05, ≤ 0.60, summing to 1.0), or None on failure.
        """
        section_summary = ", ".join(s.name for s in sections[:10])

        tool = {
            "type": "function",
            "function": {
                "name": "infer_weights",
                "description": (
                    "Infer the relative importance of scoring dimensions for this job description."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "skills": {
                            "type": "number",
                            "description": "Weight for technical skills match (0.05-0.60)",
                        },
                        "experience": {
                            "type": "number",
                            "description": "Weight for experience relevance (0.05-0.60)",
                        },
                        "seniority": {
                            "type": "number",
                            "description": "Weight for seniority/level alignment (0.05-0.60)",
                        },
                        "industry": {
                            "type": "number",
                            "description": "Weight for industry/domain knowledge (0.05-0.60)",
                        },
                        "reasoning": {
                            "type": "string",
                            "description": "Brief explanation of weight choices",
                        },
                    },
                    "required": ["skills", "experience", "seniority", "industry", "reasoning"],
                },
            },
        }

        try:
            result = await self._llm_client.call_with_tools(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Given a job description, determine the relative importance of four "
                            "scoring dimensions: skills, experience, seniority, and industry. "
                            "Weights must sum to 1.0. Each weight must be between 0.05 and 0.60. "
                            "A VP role should weight seniority higher; a junior dev role should "
                            "weight skills higher; a domain-specific role should weight industry higher."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Job description (seniority: {seniority_level}, "
                            f"sections: {section_summary}):\n\n{clean_text[:3000]}"
                        ),
                    },
                ],
                tools=[tool],
                model=Models.FLASH,
                tool_choice={"type": "function", "function": {"name": "infer_weights"}},
            )

            args = result["arguments"]
            weights = {
                "skills": float(args["skills"]),
                "experience": float(args["experience"]),
                "seniority": float(args["seniority"]),
                "industry": float(args["industry"]),
            }

            # Validate ranges and sum
            for v in weights.values():
                if v < 0.05 or v > 0.60:
                    logger.warning("Weight out of range: %s — falling back to defaults", weights)
                    return None

            total = sum(weights.values())
            if abs(total - 1.0) > 0.01:
                logger.warning("Weights sum to %.3f, not 1.0 — falling back to defaults", total)
                return None

            logger.info(
                "Inferred scoring weights: %s (reasoning: %s)",
                weights,
                args.get("reasoning", ""),
            )
            return weights

        except Exception:
            logger.exception("Failed to infer scoring weights — falling back to defaults")
            return None

    async def _store_result(
        self,
        result: NormalizedJD,
        parsed_document_id: str,
        pipeline_run_id: str | None,
        *,
        cache_hit: bool = False,
        model_used: str | None = None,
    ) -> None:
        """Store the normalization result in normalized_jds table."""
        row = {
            "parsed_document_id": parsed_document_id,
            "clean_text": result.clean_text,
            "detected_sections": [s.model_dump() for s in result.detected_sections],
            "ai_summary": result.ai_summary,
            "tone": result.tone,
            "seniority_level": result.seniority_level,
            "skill_clusters": result.skill_clusters,
            "detection_method": result.detection_method,
            "confidence_scores": result.confidence_scores.model_dump(),
            "scoring_weights": result.scoring_weights,
            "model_used": model_used,
        }
        if pipeline_run_id:
            row["pipeline_run_id"] = pipeline_run_id

        await self._supabase.table("normalized_jds").insert(row).execute()

    @staticmethod
    def _build_skill_clusters(skills: list) -> list[dict]:
        """Group skills by category into clusters."""
        clusters: dict[str, list[dict]] = {}
        for skill in skills:
            category = skill.category
            if category not in clusters:
                clusters[category] = []
            clusters[category].append(
                {
                    "name": skill.name,
                    "required": skill.required,
                    "tier": getattr(skill, "tier", "supporting"),
                }
            )

        return [
            {"cluster": category, "skills": category_skills}
            for category, category_skills in clusters.items()
        ]
