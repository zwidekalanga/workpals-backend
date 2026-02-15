"""Scoring service orchestrator — coordinates all sub-matchers."""

import logging
from typing import Any

from app.core.cache import LLMCache
from app.core.embeddings import EmbeddingClient
from app.core.llm import LLMClient
from app.services.cv_structure.schemas import ParsedCV
from app.services.export.patch_applicator import apply_structured_patches
from app.services.normalization.schemas import NormalizedJD
from app.services.scoring.chunker import store_embeddings
from app.services.scoring.evidence_extractor import EvidenceExtractor
from app.services.scoring.experience_matcher import ExperienceMatcher
from app.services.scoring.schemas import MatchReport, MatchScores
from app.services.scoring.scorer import DEFAULT_WEIGHTS, WeightedScorer
from app.services.scoring.semantic_matcher import SemanticMatcher
from app.services.scoring.skill_inferrer import SkillInferrer
from app.services.scoring.skill_matcher import SkillMatcher

logger = logging.getLogger(__name__)


class ScoringService:
    def __init__(
        self,
        supabase: Any,
        llm_client: LLMClient,
        embedding_client: EmbeddingClient,
        llm_cache: LLMCache | None = None,
    ):
        self._supabase = supabase
        self._llm_client = llm_client
        self._embedding_client = embedding_client
        self._cache = llm_cache
        self._skill_matcher = SkillMatcher()
        self._skill_inferrer = SkillInferrer(llm_client)
        self._semantic_matcher = SemanticMatcher(supabase, embedding_client)
        self._experience_matcher = ExperienceMatcher()
        self._evidence_extractor = EvidenceExtractor(llm_client)

    async def score(self, pipeline_run_id: str) -> MatchReport:
        """Score a CV against a JD for a given pipeline run.

        1. Fetch normalized_jd and cv_structure
        2. Chunk & embed both documents
        3. Run skill, semantic, and experience matchers
        4. Aggregate with weighted scorer
        5. Enhance evidence via LLM
        6. Store result in match_reports
        """
        # 1. Fetch normalized JD
        jd_resp = (
            await self._supabase.table("normalized_jds")
            .select(
                "id, parsed_document_id, clean_text, detected_sections, ai_summary, tone, seniority_level, skill_clusters, detection_method, confidence_scores, scoring_weights"
            )
            .eq("pipeline_run_id", pipeline_run_id)
            .execute()
        )
        if not jd_resp.data:
            raise ValueError(f"No normalized JD found for run {pipeline_run_id}")

        jd_row = jd_resp.data[0]
        # Build NormalizedJD from individual columns
        normalized_jd = NormalizedJD(
            clean_text=jd_row["clean_text"],
            detected_sections=jd_row["detected_sections"],
            ai_summary=jd_row.get("ai_summary"),
            tone=jd_row["tone"],
            tone_confidence=jd_row.get("confidence_scores", {}).get("tone", 0.5),
            seniority_level=jd_row["seniority_level"],
            seniority_confidence=jd_row.get("confidence_scores", {}).get("seniority", 0.5),
            skill_clusters=jd_row["skill_clusters"],
            detection_method=jd_row["detection_method"],
            confidence_scores=jd_row.get("confidence_scores", {}),
            scoring_weights=jd_row.get("scoring_weights"),
        )
        normalized_jd_id = jd_row["id"]

        # Use inferred weights if available, otherwise defaults
        weights = normalized_jd.scoring_weights

        # 2. Fetch CV structure
        cv_resp = (
            await self._supabase.table("cv_structures")
            .select("id, parsed_document_id, parsed_data")
            .eq("pipeline_run_id", pipeline_run_id)
            .execute()
        )
        if not cv_resp.data:
            raise ValueError(f"No CV structure found for run {pipeline_run_id}")

        cv_row = cv_resp.data[0]
        parsed_cv = ParsedCV(**cv_row["parsed_data"])
        cv_structure_id = cv_row["id"]
        cv_parsed_doc_id = cv_row["parsed_document_id"]

        # 3. Chunk & embed CV text for semantic matching
        cv_text_resp = (
            await self._supabase.table("parsed_documents")
            .select("extracted_text")
            .eq("id", cv_parsed_doc_id)
            .execute()
        )
        if cv_text_resp.data and cv_text_resp.data[0].get("extracted_text"):
            await store_embeddings(
                self._supabase,
                self._embedding_client,
                cv_parsed_doc_id,
                pipeline_run_id,
                cv_text_resp.data[0]["extracted_text"],
            )

        # 4. Run sub-matchers
        # Skill matching (enriched with experience technologies — Phase 1)
        cv_experience_dicts = [e.model_dump() for e in parsed_cv.experience]
        skill_result = self._skill_matcher.match(
            jd_skill_clusters=normalized_jd.skill_clusters,
            cv_skills=parsed_cv.skills,
            cv_experience=cv_experience_dicts,
        )

        # Phase 2: If there are missing skills, ask LLM for inferences
        if skill_result.missing:
            cv_skill_names = [s.name for s in parsed_cv.skills]
            exp_summary = ", ".join(
                f"{e.job_title} at {e.company}" for e in parsed_cv.experience[:5]
            )
            inferences = await self._skill_inferrer.infer(
                jd_title=(jd_row.get("ai_summary") or "")[:100],
                missing_skills=skill_result.missing,
                cv_skills=cv_skill_names,
                cv_experience_summary=exp_summary,
            )

            # Re-run match with inferences included
            if inferences:
                skill_result = self._skill_matcher.match(
                    jd_skill_clusters=normalized_jd.skill_clusters,
                    cv_skills=parsed_cv.skills,
                    cv_experience=cv_experience_dicts,
                    inferences=inferences,
                )

        skills_score = (
            skill_result.weighted_score
            if skill_result.weighted_score is not None
            else (skill_result.match_ratio * 100)
        )

        # Semantic matching
        jd_sections = [
            {"name": s.name, "content": s.content} for s in normalized_jd.detected_sections
        ]
        semantic_result = await self._semantic_matcher.match(
            jd_sections=jd_sections,
            pipeline_run_id=pipeline_run_id,
        )
        experience_score = semantic_result.similarity_score

        # Experience & seniority matching
        jd_title = (jd_row.get("ai_summary") or "")[:100]
        exp_result = self._experience_matcher.match(
            cv=parsed_cv,
            jd_seniority_level=normalized_jd.seniority_level,
            jd_detected_sections=jd_sections,
            jd_title=jd_title,
        )

        # Blend framing score into experience (Phase 4): 75% semantic + 25% framing
        if exp_result.framing_score is not None:
            experience_score = experience_score * 0.75 + exp_result.framing_score * 0.25

        # 5. Aggregate scores
        all_evidence = skill_result.evidence + semantic_result.evidence + exp_result.evidence
        scorer = WeightedScorer(weights=weights)
        scores = scorer.aggregate(
            skills_score=skills_score,
            experience_score=experience_score,
            seniority_score=exp_result.seniority_score,
            industry_score=exp_result.industry_score,
            evidence=all_evidence,
        )

        # 6. Enhance evidence via LLM
        refined_evidence, summary = await self._evidence_extractor.refine(
            scores=scores,
            evidence=all_evidence,
        )

        report = MatchReport(
            scores=scores,
            evidence=refined_evidence,
            summary=summary,
        )

        # 7. Store result
        await (
            self._supabase.table("match_reports")
            .insert(
                {
                    "pipeline_run_id": pipeline_run_id,
                    "normalized_jd_id": normalized_jd_id,
                    "cv_structure_id": cv_structure_id,
                    "overall_score": scores.overall,
                    "scores": scores.model_dump(),
                    "evidence": [e.model_dump() for e in refined_evidence],
                    "weights_used": weights or DEFAULT_WEIGHTS,
                    "model_used": "google/gemini-2.5-flash",
                    "token_usage": {},
                }
            )
            .execute()
        )

        logger.info(
            "Scoring complete: run=%s overall=%.1f evidence=%d",
            pipeline_run_id,
            scores.overall,
            len(refined_evidence),
        )

        return report

    async def rescore_skills(
        self,
        pipeline_run_id: str,
        applied_patches: list[int],
    ) -> MatchScores:
        """Re-run skill matching with applied patches. No LLM calls.

        1. Fetch existing report, CV structure, and normalized JD
        2. Apply patches to CV structure in memory
        3. Re-run SkillMatcher with patched skills + experience
        4. Re-run WeightedScorer with new skills_score
           (keep experience, seniority, industry scores unchanged)
        5. Return updated MatchScores
        """
        # Fetch match report
        report_resp = (
            await self._supabase.table("match_reports")
            .select("id, scores, fix_patches, weights_used")
            .eq("pipeline_run_id", pipeline_run_id)
            .execute()
        )
        if not report_resp.data:
            raise ValueError(f"No match report for run {pipeline_run_id}")
        report = report_resp.data[0]
        current_scores = report["scores"]
        fix_patches = report.get("fix_patches") or {}
        weights = report.get("weights_used")

        # Fetch CV structure
        cv_resp = (
            await self._supabase.table("cv_structures")
            .select("parsed_data")
            .eq("pipeline_run_id", pipeline_run_id)
            .execute()
        )
        if not cv_resp.data:
            raise ValueError(f"No CV structure for run {pipeline_run_id}")
        cv_data = cv_resp.data[0]["parsed_data"]

        # Fetch normalized JD
        jd_resp = (
            await self._supabase.table("normalized_jds")
            .select("skill_clusters")
            .eq("pipeline_run_id", pipeline_run_id)
            .execute()
        )
        if not jd_resp.data:
            raise ValueError(f"No normalized JD for run {pipeline_run_id}")
        skill_clusters = jd_resp.data[0]["skill_clusters"]

        # Apply patches to CV structure in memory
        patched_cv = apply_structured_patches(cv_data, fix_patches, applied_patches)
        parsed_cv = ParsedCV(**patched_cv)

        # Re-run SkillMatcher with patched data
        skill_result = self._skill_matcher.match(
            jd_skill_clusters=skill_clusters,
            cv_skills=parsed_cv.skills,
            cv_experience=[e.model_dump() for e in parsed_cv.experience],
        )
        new_skills_score = (
            skill_result.weighted_score
            if skill_result.weighted_score is not None
            else skill_result.match_ratio * 100
        )

        # Re-aggregate with WeightedScorer (keep other scores unchanged)
        scorer = WeightedScorer(weights=weights)
        new_scores = scorer.aggregate(
            skills_score=new_skills_score,
            experience_score=current_scores.get("experience", 0),
            seniority_score=current_scores.get("seniority", 0),
            industry_score=current_scores.get("industry", 0),
            evidence=[],
        )

        logger.info(
            "Rescore: run=%s skills %.1f→%.1f overall %.1f→%.1f",
            pipeline_run_id,
            current_scores.get("skills", 0),
            new_scores.skills,
            current_scores.get("overall", 0),
            new_scores.overall,
        )

        return new_scores
