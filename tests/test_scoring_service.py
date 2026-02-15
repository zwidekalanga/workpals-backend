from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services.scoring.schemas import MatchReport
from app.services.scoring.scorer import DEFAULT_WEIGHTS
from app.services.scoring.service import ScoringService

SAMPLE_JD_RESULT = {
    "clean_text": "Software Engineer at FinTech Corp",
    "detected_sections": [
        {
            "name": "requirements",
            "content": "5+ years Python experience",
            "confidence": 0.9,
            "detection_method": "rule_based",
        },
        {
            "name": "responsibilities",
            "content": "Build backend services",
            "confidence": 0.9,
            "detection_method": "rule_based",
        },
    ],
    "ai_summary": "Senior Python role",
    "tone": "formal",
    "tone_confidence": 0.8,
    "seniority_level": "senior",
    "seniority_confidence": 0.9,
    "skill_clusters": [
        {
            "category": "technical",
            "skills": [
                {"name": "Python", "required": True},
                {"name": "FastAPI", "required": True},
                {"name": "PostgreSQL", "required": False},
            ],
        }
    ],
    "detection_method": "hybrid",
    "confidence_scores": {
        "overall": 0.85,
        "sections": 0.9,
        "skills": 0.8,
        "seniority": 0.9,
        "tone": 0.8,
    },
}

SAMPLE_CV_RESULT = {
    "contact": {"name": "Jane Doe", "email": "jane@example.com"},
    "professional_summary": "Experienced backend engineer",
    "experience": [
        {
            "job_title": "Senior Software Engineer",
            "company": "TechCorp",
            "description": ["Built fintech payment APIs"],
            "technologies": ["Python", "FastAPI", "PostgreSQL"],
        },
    ],
    "education": [{"institution": "MIT", "degree": "BS Computer Science"}],
    "skills": [
        {"name": "Python", "category": "programming_language"},
        {"name": "FastAPI", "category": "framework"},
        {"name": "PostgreSQL", "category": "database"},
    ],
    "seniority": {
        "inferred_level": "senior",
        "confidence": 0.9,
        "total_years_experience": 7,
    },
}


def _make_supabase():
    """Create a mock Supabase client with JD and CV data."""
    supabase = MagicMock()

    # normalized_jds query — individual columns (no "result" wrapper)
    jd_chain = MagicMock()
    jd_chain.execute = AsyncMock(
        return_value=MagicMock(
            data=[
                {
                    "id": "jd-123",
                    "parsed_document_id": "parsed-jd-1",
                    **SAMPLE_JD_RESULT,
                }
            ]
        )
    )
    jd_chain.eq = MagicMock(return_value=jd_chain)
    jd_chain.select = MagicMock(return_value=jd_chain)

    # cv_structures query — parsed_data jsonb column
    cv_chain = MagicMock()
    cv_chain.execute = AsyncMock(
        return_value=MagicMock(
            data=[
                {
                    "id": "cv-123",
                    "parsed_document_id": "parsed-cv-1",
                    "parsed_data": SAMPLE_CV_RESULT,
                }
            ]
        )
    )
    cv_chain.eq = MagicMock(return_value=cv_chain)
    cv_chain.select = MagicMock(return_value=cv_chain)

    # parsed_documents query (for CV text)
    parsed_chain = MagicMock()
    parsed_chain.execute = AsyncMock(
        return_value=MagicMock(data=[{"extracted_text": "Jane Doe, Senior Software Engineer..."}])
    )
    parsed_chain.eq = MagicMock(return_value=parsed_chain)
    parsed_chain.select = MagicMock(return_value=parsed_chain)

    # document_embeddings insert
    embeddings_chain = MagicMock()
    embeddings_chain.execute = AsyncMock(return_value=MagicMock(data=[]))
    embeddings_chain.insert = MagicMock(return_value=embeddings_chain)

    # match_reports insert
    reports_chain = MagicMock()
    reports_chain.execute = AsyncMock(return_value=MagicMock(data=[]))
    reports_chain.insert = MagicMock(return_value=reports_chain)

    # RPC for semantic matching
    rpc_chain = MagicMock()
    rpc_chain.execute = AsyncMock(return_value=MagicMock(data=[]))
    supabase.rpc = MagicMock(return_value=rpc_chain)

    def table_router(name):
        if name == "normalized_jds":
            return jd_chain
        if name == "cv_structures":
            return cv_chain
        if name == "parsed_documents":
            return parsed_chain
        if name == "document_embeddings":
            return embeddings_chain
        if name == "match_reports":
            return reports_chain
        return MagicMock()

    supabase.table = MagicMock(side_effect=table_router)
    supabase._reports_chain = reports_chain
    return supabase


def _make_llm_client():
    client = MagicMock()
    client.generate = AsyncMock(return_value="Strong match for the role.")
    client.call_with_tools = AsyncMock(
        return_value={
            "arguments": {
                "evidence": [],
                "summary": "Strong match. The candidate has the required skills.",
            },
            "tool_name": "refine_evidence",
            "usage": {},
        }
    )
    return client


def _make_embedding_client():
    client = MagicMock()
    # Return 1536-dim vectors
    client.embed = AsyncMock(return_value=[0.1] * 1536)
    client.embed_batch = AsyncMock(return_value=[[0.1] * 1536])
    return client


class TestScoringService:
    async def test_score_returns_match_report(self):
        supabase = _make_supabase()
        llm = _make_llm_client()
        embed = _make_embedding_client()

        service = ScoringService(supabase, llm, embed)
        result = await service.score("run-123")

        assert isinstance(result, MatchReport)
        assert 0 <= result.scores.overall <= 100
        assert 0 <= result.scores.skills <= 100
        assert len(result.evidence) > 0
        assert result.summary

    async def test_stores_result_in_db(self):
        supabase = _make_supabase()
        llm = _make_llm_client()
        embed = _make_embedding_client()

        service = ScoringService(supabase, llm, embed)
        await service.score("run-123")

        # Verify insert was called on match_reports
        reports_chain = supabase._reports_chain
        reports_chain.insert.assert_called_once()
        insert_data = reports_chain.insert.call_args[0][0]
        assert insert_data["pipeline_run_id"] == "run-123"
        assert insert_data["normalized_jd_id"] == "jd-123"
        assert insert_data["cv_structure_id"] == "cv-123"
        assert "overall_score" in insert_data

    async def test_raises_on_missing_jd(self):
        supabase = _make_supabase()
        # Override JD query to return empty
        jd_chain = MagicMock()
        jd_chain.execute = AsyncMock(return_value=MagicMock(data=[]))
        jd_chain.eq = MagicMock(return_value=jd_chain)
        jd_chain.select = MagicMock(return_value=jd_chain)

        original_router = supabase.table.side_effect

        def patched_router(name):
            if name == "normalized_jds":
                return jd_chain
            return original_router(name)

        supabase.table.side_effect = patched_router

        llm = _make_llm_client()
        embed = _make_embedding_client()
        service = ScoringService(supabase, llm, embed)

        with pytest.raises(ValueError, match="No normalized JD"):
            await service.score("run-123")

    async def test_raises_on_missing_cv(self):
        supabase = _make_supabase()
        cv_chain = MagicMock()
        cv_chain.execute = AsyncMock(return_value=MagicMock(data=[]))
        cv_chain.eq = MagicMock(return_value=cv_chain)
        cv_chain.select = MagicMock(return_value=cv_chain)

        original_router = supabase.table.side_effect

        def patched_router(name):
            if name == "cv_structures":
                return cv_chain
            return original_router(name)

        supabase.table.side_effect = patched_router

        llm = _make_llm_client()
        embed = _make_embedding_client()
        service = ScoringService(supabase, llm, embed)

        with pytest.raises(ValueError, match="No CV structure"):
            await service.score("run-123")

    async def test_skill_matching_contributes_to_score(self):
        supabase = _make_supabase()
        llm = _make_llm_client()
        embed = _make_embedding_client()

        service = ScoringService(supabase, llm, embed)
        result = await service.score("run-123")

        # With 3/3 skills matched, skills score should be high
        assert result.scores.skills >= 80.0

    async def test_evidence_extractor_fallback(self):
        """When LLM fails, should fall back to rule-based evidence."""
        supabase = _make_supabase()
        llm = _make_llm_client()
        llm.call_with_tools = AsyncMock(side_effect=Exception("LLM failed"))
        embed = _make_embedding_client()

        service = ScoringService(supabase, llm, embed)
        result = await service.score("run-123")

        # Should still return a valid report
        assert isinstance(result, MatchReport)
        assert result.summary  # Rule-based fallback generates a summary

    async def test_uses_custom_weights_from_normalized_jd(self):
        """Custom weights from NormalizedJD should be passed to WeightedScorer."""
        supabase = _make_supabase()

        # Override JD result to include custom scoring_weights
        custom_weights = {"skills": 0.20, "experience": 0.30, "seniority": 0.35, "industry": 0.15}

        jd_chain = MagicMock()
        jd_chain.execute = AsyncMock(
            return_value=MagicMock(
                data=[
                    {
                        "id": "jd-123",
                        "parsed_document_id": "parsed-jd-1",
                        **SAMPLE_JD_RESULT,
                        "scoring_weights": custom_weights,
                    }
                ]
            )
        )
        jd_chain.eq = MagicMock(return_value=jd_chain)
        jd_chain.select = MagicMock(return_value=jd_chain)

        original_router = supabase.table.side_effect

        def patched_router(name):
            if name == "normalized_jds":
                return jd_chain
            return original_router(name)

        supabase.table.side_effect = patched_router

        llm = _make_llm_client()
        embed = _make_embedding_client()
        service = ScoringService(supabase, llm, embed)
        result = await service.score("run-123")

        assert isinstance(result, MatchReport)

        # Verify weights_used was stored in the insert
        reports_chain = supabase._reports_chain
        insert_data = reports_chain.insert.call_args[0][0]
        assert insert_data["weights_used"] == custom_weights

    async def test_none_weights_fallback_to_defaults(self):
        """When scoring_weights is None, DEFAULT_WEIGHTS should be used."""
        supabase = _make_supabase()

        # JD result without scoring_weights (None by default)
        jd_result_no_weights = {**SAMPLE_JD_RESULT}
        assert "scoring_weights" not in jd_result_no_weights  # Ensure field is absent

        llm = _make_llm_client()
        embed = _make_embedding_client()
        service = ScoringService(supabase, llm, embed)
        result = await service.score("run-123")

        assert isinstance(result, MatchReport)

        # Verify DEFAULT_WEIGHTS stored
        reports_chain = supabase._reports_chain
        insert_data = reports_chain.insert.call_args[0][0]
        assert insert_data["weights_used"] == DEFAULT_WEIGHTS
