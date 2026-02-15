from unittest.mock import AsyncMock, MagicMock

from app.core.pipeline import try_start_scoring


def _make_supabase(completed_stages: list[str]):
    """Create a mock Supabase client that returns the given completed stages."""
    supabase = MagicMock()

    events_data = [{"stage": stage, "status": "completed"} for stage in completed_stages]

    chain = MagicMock()
    chain.execute = AsyncMock(return_value=MagicMock(data=events_data))
    chain.eq = MagicMock(return_value=chain)
    chain.in_ = MagicMock(return_value=chain)
    chain.select = MagicMock(return_value=chain)

    supabase.table = MagicMock(return_value=chain)
    return supabase


def _make_redis():
    redis = MagicMock()
    redis.enqueue_job = AsyncMock(return_value=MagicMock(job_id="test-job"))
    return redis


class TestTryStartScoring:
    async def test_enqueues_when_both_branches_complete(self):
        supabase = _make_supabase(["normalizing", "structuring"])
        redis = _make_redis()

        result = await try_start_scoring(supabase, redis, "run-123")

        assert result == "run-123:score_match"
        redis.enqueue_job.assert_called_once_with(
            "score_match", "run-123", _job_id="run-123:score_match"
        )

    async def test_returns_none_when_only_normalizing_complete(self):
        supabase = _make_supabase(["normalizing"])
        redis = _make_redis()

        result = await try_start_scoring(supabase, redis, "run-123")

        assert result is None
        redis.enqueue_job.assert_not_called()

    async def test_returns_none_when_only_structuring_complete(self):
        supabase = _make_supabase(["structuring"])
        redis = _make_redis()

        result = await try_start_scoring(supabase, redis, "run-123")

        assert result is None
        redis.enqueue_job.assert_not_called()

    async def test_returns_none_when_neither_complete(self):
        supabase = _make_supabase([])
        redis = _make_redis()

        result = await try_start_scoring(supabase, redis, "run-123")

        assert result is None
        redis.enqueue_job.assert_not_called()

    async def test_deterministic_job_id(self):
        """Job ID is deterministic to prevent duplicate enqueue from both branches."""
        supabase = _make_supabase(["normalizing", "structuring"])
        redis = _make_redis()

        result1 = await try_start_scoring(supabase, redis, "run-abc")
        result2 = await try_start_scoring(supabase, redis, "run-abc")

        assert result1 == result2 == "run-abc:score_match"

    async def test_uses_correct_table_and_filters(self):
        supabase = _make_supabase(["normalizing", "structuring"])
        redis = _make_redis()

        await try_start_scoring(supabase, redis, "run-123")

        supabase.table.assert_called_with("pipeline_events")
        chain = supabase.table.return_value
        chain.select.assert_called_with("stage, status")
        chain.eq.assert_any_call("pipeline_run_id", "run-123")
        chain.in_.assert_called_with("stage", ["normalizing", "structuring"])
