from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services.normalization.service import NormalizationService

SAMPLE_JD = """
Software Engineer

About Us
We build great software for financial institutions.

Responsibilities
- Design and implement backend services using Python and FastAPI
- Write clean, maintainable code with comprehensive tests
- Participate in code reviews and architectural discussions

Requirements
- 5+ years of experience with Python
- Strong understanding of REST APIs
- Experience with PostgreSQL and Redis
- Familiarity with Docker

Preferred Qualifications
- Experience with Kubernetes and CI/CD pipelines
- Knowledge of microservices architecture

Benefits
- Competitive salary
- Remote work options
"""


@pytest.fixture
def mock_supabase():
    client = MagicMock()

    # parsed_documents lookup
    parsed_chain = MagicMock()
    parsed_chain.execute = AsyncMock(return_value=MagicMock(data=[{"extracted_text": SAMPLE_JD}]))
    parsed_chain.eq = MagicMock(return_value=parsed_chain)
    parsed_chain.select = MagicMock(return_value=parsed_chain)

    # normalized_jds insert
    insert_chain = MagicMock()
    insert_chain.execute = AsyncMock(return_value=MagicMock(data=[]))
    insert_chain.insert = MagicMock(return_value=insert_chain)

    def table_router(name):
        if name == "parsed_documents":
            return parsed_chain
        if name == "normalized_jds":
            return insert_chain
        return MagicMock()

    client.table = MagicMock(side_effect=table_router)
    return client


@pytest.fixture
def mock_llm_client():
    client = MagicMock()
    # generate() for AI summary
    client.generate = AsyncMock(return_value="A senior Python role building backend services.")
    # call_with_tools() for LLM fallback (may or may not be called)
    client.call_with_tools = AsyncMock(
        return_value={
            "arguments": {
                "sections": [],
                "skills": [],
                "level": "senior",
                "confidence": 0.8,
                "reasoning": "test",
            },
            "tool_name": "test",
            "usage": {},
        }
    )
    return client


@pytest.fixture
def mock_cache():
    cache = MagicMock()
    cache.get = AsyncMock(return_value=None)  # No cache hit by default
    cache.put = AsyncMock()
    return cache


class TestNormalizationService:
    async def test_normalizes_jd_text(self, mock_supabase, mock_llm_client, mock_cache):
        service = NormalizationService(
            supabase=mock_supabase,
            llm_client=mock_llm_client,
            llm_cache=mock_cache,
        )

        result = await service.normalize("parsed-doc-123", "run-456")

        assert result.clean_text  # Non-empty cleaned text
        assert result.ai_summary is not None
        assert result.tone in ("formal", "friendly", "technical", "startup_casual")
        assert result.seniority_level  # Non-empty
        assert result.confidence_scores.overall > 0

    async def test_detects_sections(self, mock_supabase, mock_llm_client, mock_cache):
        service = NormalizationService(
            supabase=mock_supabase,
            llm_client=mock_llm_client,
            llm_cache=mock_cache,
        )

        result = await service.normalize("parsed-doc-123")

        section_names = [s.name for s in result.detected_sections]
        assert "responsibilities" in section_names
        assert "requirements" in section_names

    async def test_extracts_skills(self, mock_supabase, mock_llm_client, mock_cache):
        service = NormalizationService(
            supabase=mock_supabase,
            llm_client=mock_llm_client,
            llm_cache=mock_cache,
        )

        result = await service.normalize("parsed-doc-123")

        all_skills = []
        for cluster in result.skill_clusters:
            all_skills.extend(s["name"] for s in cluster["skills"])

        assert "Python" in all_skills
        assert "PostgreSQL" in all_skills

    async def test_stores_result_in_db(self, mock_supabase, mock_llm_client, mock_cache):
        service = NormalizationService(
            supabase=mock_supabase,
            llm_client=mock_llm_client,
            llm_cache=mock_cache,
        )

        await service.normalize("parsed-doc-123", "run-456")

        # Verify insert was called on normalized_jds
        insert_chain = mock_supabase.table("normalized_jds")
        insert_chain.insert.assert_called_once()
        insert_data = insert_chain.insert.call_args[0][0]
        assert insert_data["parsed_document_id"] == "parsed-doc-123"
        assert insert_data["pipeline_run_id"] == "run-456"

    async def test_caches_result(self, mock_supabase, mock_llm_client, mock_cache):
        service = NormalizationService(
            supabase=mock_supabase,
            llm_client=mock_llm_client,
            llm_cache=mock_cache,
        )

        await service.normalize("parsed-doc-123")

        mock_cache.put.assert_called_once()
        put_args = mock_cache.put.call_args
        assert put_args[0][1] == "jd_normalization"  # operation

    async def test_returns_cached_result_on_hit(self, mock_supabase, mock_llm_client, mock_cache):
        mock_cache.get.return_value = {
            "clean_text": "cached clean text",
            "detected_sections": [],
            "ai_summary": "cached summary",
            "tone": "formal",
            "tone_confidence": 0.8,
            "seniority_level": "senior",
            "seniority_confidence": 0.9,
            "skill_clusters": [],
            "detection_method": "rule_based",
            "confidence_scores": {
                "overall": 0.85,
                "sections": 0.9,
                "skills": 0.8,
                "seniority": 0.9,
                "tone": 0.8,
            },
        }

        service = NormalizationService(
            supabase=mock_supabase,
            llm_client=mock_llm_client,
            llm_cache=mock_cache,
        )

        result = await service.normalize("parsed-doc-123")

        assert result.ai_summary == "cached summary"
        # LLM should NOT have been called for summary
        mock_llm_client.generate.assert_not_called()

    async def test_works_without_cache(self, mock_supabase, mock_llm_client):
        service = NormalizationService(
            supabase=mock_supabase,
            llm_client=mock_llm_client,
            llm_cache=None,  # No cache
        )

        result = await service.normalize("parsed-doc-123")

        assert result.clean_text  # Should still work

    async def test_raises_on_missing_document(self, mock_supabase, mock_llm_client):
        parsed_chain = MagicMock()
        parsed_chain.execute = AsyncMock(return_value=MagicMock(data=[]))
        parsed_chain.eq = MagicMock(return_value=parsed_chain)
        parsed_chain.select = MagicMock(return_value=parsed_chain)
        mock_supabase.table = MagicMock(return_value=parsed_chain)

        service = NormalizationService(
            supabase=mock_supabase,
            llm_client=mock_llm_client,
        )

        with pytest.raises(ValueError, match="not found"):
            await service.normalize("nonexistent-id")


class TestInferScoringWeights:
    async def test_returns_valid_weights(self, mock_supabase, mock_llm_client, mock_cache):
        """LLM returns valid weights — they should be passed through."""
        mock_llm_client.call_with_tools = AsyncMock(
            return_value={
                "arguments": {
                    "skills": 0.35,
                    "experience": 0.30,
                    "seniority": 0.25,
                    "industry": 0.10,
                    "reasoning": "Tech-heavy role needs strong skills focus",
                },
                "tool_name": "infer_weights",
                "usage": {},
            }
        )

        service = NormalizationService(
            supabase=mock_supabase,
            llm_client=mock_llm_client,
            llm_cache=mock_cache,
        )

        result = await service.normalize("parsed-doc-123")

        assert result.scoring_weights is not None
        assert result.scoring_weights["skills"] == 0.35
        assert result.scoring_weights["experience"] == 0.30
        assert result.scoring_weights["seniority"] == 0.25
        assert result.scoring_weights["industry"] == 0.10
        assert abs(sum(result.scoring_weights.values()) - 1.0) < 0.01

    async def test_returns_none_on_llm_failure(self, mock_supabase, mock_cache):
        """When LLM fails, scoring_weights should be None (defaults used)."""
        llm_client = MagicMock()
        # generate() still works for AI summary
        llm_client.generate = AsyncMock(return_value="A senior Python role.")
        # call_with_tools fails for weight inference but works for other fallbacks
        llm_client.call_with_tools = AsyncMock(side_effect=Exception("LLM unavailable"))

        service = NormalizationService(
            supabase=mock_supabase,
            llm_client=llm_client,
            llm_cache=mock_cache,
        )

        result = await service.normalize("parsed-doc-123")

        # Should still complete, but without inferred weights
        assert result.scoring_weights is None
        assert result.clean_text  # Pipeline still completes

    async def test_returns_none_when_weights_dont_sum_to_one(
        self, mock_supabase, mock_llm_client, mock_cache
    ):
        """Weights that don't sum to 1.0 should be rejected."""
        mock_llm_client.call_with_tools = AsyncMock(
            return_value={
                "arguments": {
                    "skills": 0.40,
                    "experience": 0.40,
                    "seniority": 0.30,
                    "industry": 0.20,
                    "reasoning": "Bad math",
                },
                "tool_name": "infer_weights",
                "usage": {},
            }
        )

        service = NormalizationService(
            supabase=mock_supabase,
            llm_client=mock_llm_client,
            llm_cache=mock_cache,
        )

        result = await service.normalize("parsed-doc-123")

        assert result.scoring_weights is None

    async def test_returns_none_when_weight_out_of_range(
        self, mock_supabase, mock_llm_client, mock_cache
    ):
        """Individual weights outside 0.05-0.60 should be rejected."""
        mock_llm_client.call_with_tools = AsyncMock(
            return_value={
                "arguments": {
                    "skills": 0.80,
                    "experience": 0.10,
                    "seniority": 0.05,
                    "industry": 0.05,
                    "reasoning": "Skills dominate",
                },
                "tool_name": "infer_weights",
                "usage": {},
            }
        )

        service = NormalizationService(
            supabase=mock_supabase,
            llm_client=mock_llm_client,
            llm_cache=mock_cache,
        )

        result = await service.normalize("parsed-doc-123")

        assert result.scoring_weights is None
