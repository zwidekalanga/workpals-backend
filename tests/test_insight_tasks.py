from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.tasks.insights import (
    _fetch_insight_context,
    _store_insight,
    generate_explanations,
    generate_patches,
    generate_questions,
    generate_readiness,
    generate_strategy,
)

PATCH_FINISH = "app.tasks.insights.finish_insight_task"


@pytest.fixture
def mock_supabase():
    """Create a mock async Supabase client with chaining support."""
    client = AsyncMock()
    client.table = MagicMock(return_value=client)
    client.select = MagicMock(return_value=client)
    client.insert = MagicMock(return_value=client)
    client.update = MagicMock(return_value=client)
    client.eq = MagicMock(return_value=client)
    client.in_ = MagicMock(return_value=client)
    client.order = MagicMock(return_value=client)
    client.execute = AsyncMock()
    return client


@pytest.fixture
def mock_settings():
    settings = MagicMock()
    settings.openrouter_api_key.get_secret_value.return_value = "test-key"
    return settings


@pytest.fixture
def mock_redis():
    redis = AsyncMock()
    redis.enqueue_job = AsyncMock(return_value=MagicMock(job_id="test-job"))
    return redis


@pytest.fixture
def sample_report():
    return {
        "id": "report-123",
        "pipeline_run_id": "run-123",
        "overall_score": 65,
        "scores": {
            "overall": 65,
            "skills": 70,
            "experience": 60,
            "seniority": 65,
            "industry": 55,
        },
        "evidence": [
            {"category": "skills", "claim": "Python match", "strength": "strong"},
        ],
        "fix_patches": None,
        "explanations": None,
        "readiness_summary": None,
        "career_strategy": None,
        "hiring_questions": None,
    }


class TestFetchInsightContext:
    async def test_fetches_all_required_data(self, mock_supabase, sample_report):
        # Match report, cv_structures (parsed_data), normalized_jds (ai_summary, clean_text)
        mock_supabase.execute.side_effect = [
            MagicMock(data=[sample_report]),
            MagicMock(data=[{"parsed_data": {"sections": [], "skills": []}}]),
            MagicMock(data=[{"ai_summary": "Backend developer role", "clean_text": "..."}]),
        ]

        context = await _fetch_insight_context(mock_supabase, "run-123")

        assert context["match_report_id"] == "report-123"
        assert context["scores"]["overall"] == 65
        assert context["jd_summary"] == "Backend developer role"

    async def test_falls_back_to_clean_text_when_ai_summary_is_whitespace(
        self, mock_supabase, sample_report
    ):
        mock_supabase.execute.side_effect = [
            MagicMock(data=[sample_report]),
            MagicMock(data=[{"parsed_data": {"skills": []}}]),
            MagicMock(data=[{"ai_summary": "\n", "clean_text": "Actual JD content here"}]),
        ]

        context = await _fetch_insight_context(mock_supabase, "run-123")

        assert context["jd_summary"] == "Actual JD content here"

    async def test_falls_back_to_clean_text_when_ai_summary_is_none(
        self, mock_supabase, sample_report
    ):
        mock_supabase.execute.side_effect = [
            MagicMock(data=[sample_report]),
            MagicMock(data=[{"parsed_data": {"skills": []}}]),
            MagicMock(data=[{"ai_summary": None, "clean_text": "JD from clean_text"}]),
        ]

        context = await _fetch_insight_context(mock_supabase, "run-123")

        assert context["jd_summary"] == "JD from clean_text"

    async def test_raises_on_missing_report(self, mock_supabase):
        mock_supabase.execute.return_value = MagicMock(data=[])

        with pytest.raises(ValueError, match="No match report"):
            await _fetch_insight_context(mock_supabase, "run-missing")


class TestStoreInsight:
    async def test_updates_correct_column(self, mock_supabase):
        mock_supabase.execute.return_value = MagicMock(data=[{}])

        await _store_insight(mock_supabase, "report-123", "fix_patches", {"patches": []})

        mock_supabase.table.assert_called_with("match_reports")
        mock_supabase.update.assert_called_with({"fix_patches": {"patches": []}})
        mock_supabase.eq.assert_called_with("id", "report-123")


class TestInsightTasks:
    """Test that each task correctly orchestrates engine + storage + chaining."""

    @patch("app.tasks.insights.PatchEngine")
    @patch("app.tasks.insights.LLMClient")
    @patch(PATCH_FINISH)
    @patch("app.tasks.insights._store_insight")
    @patch("app.tasks.insights._fetch_insight_context")
    async def test_generate_patches_task(
        self,
        mock_fetch,
        mock_store,
        mock_enqueue,
        mock_llm_cls,
        mock_engine_cls,
        mock_supabase,
        mock_settings,
        mock_redis,
    ):
        mock_fetch.return_value = {"match_report_id": "r1", "scores": {}, "evidence": []}
        mock_engine = AsyncMock()
        mock_engine.generate.return_value = {
            "patches": [{"section": "skills"}],
            "guardrail_notes": [],
        }
        mock_engine_cls.return_value = mock_engine

        ctx = {
            "supabase": mock_supabase,
            "settings": mock_settings,
            "redis": mock_redis,
            "job_try": 1,
        }

        # Call the unwrapped function (bypass pipeline_stage decorator)
        result = await generate_patches.__wrapped__(ctx, "run-1")

        mock_store.assert_called_once()
        mock_enqueue.assert_called_once_with(mock_redis, mock_supabase, "generate_patches", "run-1")
        assert result["patches_count"] == 1

    @patch("app.tasks.insights.ExplanationEngine")
    @patch("app.tasks.insights.LLMClient")
    @patch(PATCH_FINISH)
    @patch("app.tasks.insights._store_insight")
    @patch("app.tasks.insights._fetch_insight_context")
    async def test_generate_explanations_task(
        self,
        mock_fetch,
        mock_store,
        mock_enqueue,
        mock_llm_cls,
        mock_engine_cls,
        mock_supabase,
        mock_settings,
        mock_redis,
    ):
        mock_fetch.return_value = {"match_report_id": "r1", "scores": {}, "evidence": []}
        mock_engine = AsyncMock()
        mock_engine.generate.return_value = {
            "explanations": [{"category": "skills"}],
            "overall_narrative": "",
        }
        mock_engine_cls.return_value = mock_engine

        ctx = {
            "supabase": mock_supabase,
            "settings": mock_settings,
            "redis": mock_redis,
            "job_try": 1,
        }

        result = await generate_explanations.__wrapped__(ctx, "run-1")

        mock_enqueue.assert_called_once_with(
            mock_redis, mock_supabase, "generate_explanations", "run-1"
        )
        assert result["explanations_count"] == 1

    @patch("app.tasks.insights.ReadinessEngine")
    @patch("app.tasks.insights.LLMClient")
    @patch(PATCH_FINISH)
    @patch("app.tasks.insights._store_insight")
    @patch("app.tasks.insights._fetch_insight_context")
    async def test_generate_readiness_task(
        self,
        mock_fetch,
        mock_store,
        mock_enqueue,
        mock_llm_cls,
        mock_engine_cls,
        mock_supabase,
        mock_settings,
        mock_redis,
    ):
        mock_fetch.return_value = {"match_report_id": "r1", "scores": {}, "evidence": []}
        mock_engine = AsyncMock()
        mock_engine.generate.return_value = {"readiness": {"level": "ready"}}
        mock_engine_cls.return_value = mock_engine

        ctx = {
            "supabase": mock_supabase,
            "settings": mock_settings,
            "redis": mock_redis,
            "job_try": 1,
        }

        result = await generate_readiness.__wrapped__(ctx, "run-1")

        mock_enqueue.assert_called_once_with(
            mock_redis, mock_supabase, "generate_readiness", "run-1"
        )
        assert result["readiness_level"] == "ready"

    @patch("app.tasks.insights.StrategyEngine")
    @patch("app.tasks.insights.LLMClient")
    @patch(PATCH_FINISH)
    @patch("app.tasks.insights._store_insight")
    @patch("app.tasks.insights._fetch_insight_context")
    async def test_generate_strategy_task(
        self,
        mock_fetch,
        mock_store,
        mock_enqueue,
        mock_llm_cls,
        mock_engine_cls,
        mock_supabase,
        mock_settings,
        mock_redis,
    ):
        mock_fetch.return_value = {"match_report_id": "r1", "scores": {}, "evidence": []}
        mock_engine = AsyncMock()
        mock_engine.generate.return_value = {
            "quick_wins": [{}],
            "long_term": [{}, {}],
            "guardrail_notes": [],
        }
        mock_engine_cls.return_value = mock_engine

        ctx = {
            "supabase": mock_supabase,
            "settings": mock_settings,
            "redis": mock_redis,
            "job_try": 1,
        }

        result = await generate_strategy.__wrapped__(ctx, "run-1")

        assert result["quick_wins"] == 1
        assert result["long_term"] == 2

    @patch("app.tasks.insights.QuestionsEngine")
    @patch("app.tasks.insights.LLMClient")
    @patch(PATCH_FINISH)
    @patch("app.tasks.insights._store_insight")
    @patch("app.tasks.insights._fetch_insight_context")
    async def test_generate_questions_task(
        self,
        mock_fetch,
        mock_store,
        mock_enqueue,
        mock_llm_cls,
        mock_engine_cls,
        mock_supabase,
        mock_settings,
        mock_redis,
    ):
        mock_fetch.return_value = {"match_report_id": "r1", "scores": {}, "evidence": []}
        mock_engine = AsyncMock()
        mock_engine.generate.return_value = {"questions": [{"q": 1}, {"q": 2}, {"q": 3}]}
        mock_engine_cls.return_value = mock_engine

        ctx = {
            "supabase": mock_supabase,
            "settings": mock_settings,
            "redis": mock_redis,
            "job_try": 1,
        }

        result = await generate_questions.__wrapped__(ctx, "run-1")

        mock_enqueue.assert_called_once_with(
            mock_redis, mock_supabase, "generate_questions", "run-1"
        )
        assert result["questions_count"] == 3
