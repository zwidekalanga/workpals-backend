import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.core.pipeline import (
    INSIGHT_STAGES,
    PIPELINE_GRAPH,
    enqueue_all_insights,
    enqueue_next_stage,
    pipeline_stage,
    record_pipeline_event,
    try_complete_insights,
)


@pytest.fixture
def mock_supabase():
    """Mock Supabase client with chained query builder."""
    client = MagicMock()

    # Default chain: table().insert().execute() / table().select().eq().execute() etc.
    chain = MagicMock()
    chain.execute = AsyncMock(return_value=MagicMock(data=[]))
    chain.eq = MagicMock(return_value=chain)
    chain.select = MagicMock(return_value=chain)
    chain.insert = MagicMock(return_value=chain)
    chain.update = MagicMock(return_value=chain)
    client.table = MagicMock(return_value=chain)

    return client


@pytest.fixture
def mock_redis():
    """Mock arq redis pool."""
    redis = AsyncMock()
    redis.enqueue_job = AsyncMock(return_value=MagicMock(job_id="test-job-id"))
    return redis


class TestPipelineGraph:
    def test_jd_routes_to_normalize(self):
        assert PIPELINE_GRAPH[("parse_document", "jd")] == "normalize_jd"

    def test_cv_routes_to_detect_structure(self):
        assert PIPELINE_GRAPH[("parse_document", "cv")] == "detect_cv_structure"

    def test_terminal_stages_not_in_graph(self):
        assert ("normalize_jd", "jd") not in PIPELINE_GRAPH
        assert ("detect_cv_structure", "cv") not in PIPELINE_GRAPH


class TestRecordPipelineEvent:
    async def test_inserts_correct_row(self, mock_supabase):
        await record_pipeline_event(
            mock_supabase,
            pipeline_run_id="run-123",
            stage="normalizing",
            status="started",
            job_id="job-456",
            job_try=1,
        )

        mock_supabase.table.assert_called_with("pipeline_events")
        chain = mock_supabase.table.return_value
        insert_call = chain.insert.call_args[0][0]

        assert insert_call["pipeline_run_id"] == "run-123"
        assert insert_call["stage"] == "normalizing"
        assert insert_call["status"] == "started"
        assert insert_call["job_id"] == "job-456"
        assert insert_call["job_try"] == 1
        assert insert_call["metadata"] == {}

    async def test_includes_error_when_provided(self, mock_supabase):
        await record_pipeline_event(
            mock_supabase,
            pipeline_run_id="run-123",
            stage="normalizing",
            status="failed",
            error="LLM timeout",
        )

        chain = mock_supabase.table.return_value
        insert_call = chain.insert.call_args[0][0]
        assert insert_call["error"] == "LLM timeout"

    async def test_includes_metadata_when_provided(self, mock_supabase):
        await record_pipeline_event(
            mock_supabase,
            pipeline_run_id="run-123",
            stage="normalizing",
            status="completed",
            metadata={"duration_ms": 1234},
        )

        chain = mock_supabase.table.return_value
        insert_call = chain.insert.call_args[0][0]
        assert insert_call["metadata"] == {"duration_ms": 1234}

    async def test_does_not_raise_on_db_error(self, mock_supabase):
        chain = mock_supabase.table.return_value
        chain.execute = AsyncMock(side_effect=Exception("DB connection lost"))

        # Should not raise
        await record_pipeline_event(
            mock_supabase,
            pipeline_run_id="run-123",
            stage="normalizing",
            status="started",
        )


class TestEnqueueNextStage:
    async def test_enqueues_normalize_jd_after_parse(self, mock_redis):
        job_id = await enqueue_next_stage(
            mock_redis,
            current_stage="parse_document",
            doc_type="jd",
            pipeline_run_id="run-123",
        )

        mock_redis.enqueue_job.assert_called_once_with(
            "normalize_jd",
            "run-123",
            _job_id="run-123:normalize_jd",
        )
        assert job_id == "run-123:normalize_jd"

    async def test_enqueues_detect_cv_structure_after_parse(self, mock_redis):
        job_id = await enqueue_next_stage(
            mock_redis,
            current_stage="parse_document",
            doc_type="cv",
            pipeline_run_id="run-456",
        )

        mock_redis.enqueue_job.assert_called_once_with(
            "detect_cv_structure",
            "run-456",
            _job_id="run-456:detect_cv_structure",
        )
        assert job_id == "run-456:detect_cv_structure"

    async def test_returns_none_for_terminal_stage(self, mock_redis):
        job_id = await enqueue_next_stage(
            mock_redis,
            current_stage="normalize_jd",
            doc_type="jd",
            pipeline_run_id="run-789",
        )

        assert job_id is None
        mock_redis.enqueue_job.assert_not_called()

    async def test_returns_none_for_unknown_stage(self, mock_redis):
        job_id = await enqueue_next_stage(
            mock_redis,
            current_stage="unknown_stage",
            doc_type="jd",
            pipeline_run_id="run-000",
        )

        assert job_id is None
        mock_redis.enqueue_job.assert_not_called()


class TestPipelineStageDecorator:
    def _make_ctx(self, mock_supabase, status="processing"):
        """Build a mock arq context with pipeline_runs returning the given status."""
        # Reset supabase mock for pipeline_runs lookup
        runs_chain = MagicMock()
        runs_chain.execute = AsyncMock(return_value=MagicMock(data=[{"status": status}]))
        runs_chain.eq = MagicMock(return_value=runs_chain)
        runs_chain.select = MagicMock(return_value=runs_chain)

        events_chain = MagicMock()
        events_chain.execute = AsyncMock(return_value=MagicMock(data=[]))
        events_chain.insert = MagicMock(return_value=events_chain)

        update_chain = MagicMock()
        update_chain.execute = AsyncMock(return_value=MagicMock(data=[]))
        update_chain.eq = MagicMock(return_value=update_chain)
        update_chain.update = MagicMock(return_value=update_chain)

        def table_router(name):
            if name == "pipeline_runs":
                return runs_chain
            if name == "pipeline_events":
                return events_chain
            return MagicMock()

        mock_supabase.table = MagicMock(side_effect=table_router)

        # Store references for assertions
        mock_supabase._runs_chain = runs_chain
        mock_supabase._events_chain = events_chain

        return {
            "supabase": mock_supabase,
            "job_try": 1,
            "job_id": "test-job-123",
            "max_tries": 3,
        }

    async def test_records_started_and_completed_on_success(self, mock_supabase):
        ctx = self._make_ctx(mock_supabase)

        @pipeline_stage("normalizing")
        async def my_job(ctx, pipeline_run_id):
            return {"result": "ok"}

        result = await my_job(ctx, "run-123")

        assert result == {"result": "ok"}

        # Verify pipeline_events inserts: started + completed
        events_chain = mock_supabase._events_chain
        assert events_chain.insert.call_count == 2

        calls = [c[0][0] for c in events_chain.insert.call_args_list]
        assert calls[0]["status"] == "started"
        assert calls[0]["stage"] == "normalizing"
        assert calls[1]["status"] == "completed"
        assert calls[1]["stage"] == "normalizing"
        assert "duration_ms" in calls[1]["metadata"]

    async def test_records_started_and_failed_on_exception(self, mock_supabase):
        ctx = self._make_ctx(mock_supabase)
        ctx["job_try"] = 1  # Not final attempt

        @pipeline_stage("normalizing")
        async def my_failing_job(ctx, pipeline_run_id):
            raise ValueError("Something broke")

        with pytest.raises(ValueError, match="Something broke"):
            await my_failing_job(ctx, "run-123")

        events_chain = mock_supabase._events_chain
        assert events_chain.insert.call_count == 2

        calls = [c[0][0] for c in events_chain.insert.call_args_list]
        assert calls[0]["status"] == "started"
        assert calls[1]["status"] == "failed"
        assert calls[1]["error"] == "Something broke"

    async def test_updates_pipeline_runs_on_final_attempt(self, mock_supabase):
        ctx = self._make_ctx(mock_supabase)
        ctx["job_try"] = 3  # Final attempt (max_tries=3)

        # Add update chain to pipeline_runs
        runs_chain = mock_supabase._runs_chain
        runs_chain.update = MagicMock(return_value=runs_chain)

        @pipeline_stage("normalizing")
        async def my_failing_job(ctx, pipeline_run_id):
            raise ValueError("Final failure")

        with pytest.raises(ValueError):
            await my_failing_job(ctx, "run-123")

        # Verify pipeline_runs.status was updated to 'failed'
        runs_chain.update.assert_called_once()
        update_data = runs_chain.update.call_args[0][0]
        assert update_data["status"] == "failed"
        assert "normalizing: Final failure" in update_data["error"]

    async def test_does_not_update_pipeline_runs_on_non_final_attempt(self, mock_supabase):
        ctx = self._make_ctx(mock_supabase)
        ctx["job_try"] = 1  # Not final

        runs_chain = mock_supabase._runs_chain
        runs_chain.update = MagicMock(return_value=runs_chain)

        @pipeline_stage("normalizing")
        async def my_failing_job(ctx, pipeline_run_id):
            raise ValueError("Transient error")

        with pytest.raises(ValueError):
            await my_failing_job(ctx, "run-123")

        # pipeline_runs.update should NOT have been called
        runs_chain.update.assert_not_called()

    async def test_skips_execution_when_pipeline_cancelled(self, mock_supabase):
        ctx = self._make_ctx(mock_supabase, status="cancelled")

        handler_called = False

        @pipeline_stage("normalizing")
        async def my_job(ctx, pipeline_run_id):
            nonlocal handler_called
            handler_called = True
            return {"result": "should not happen"}

        result = await my_job(ctx, "run-123")

        assert not handler_called
        assert result["status"] == "cancelled"

        # Verify a 'cancelled' event was recorded
        events_chain = mock_supabase._events_chain
        calls = [c[0][0] for c in events_chain.insert.call_args_list]
        assert len(calls) == 1
        assert calls[0]["status"] == "cancelled"

    async def test_records_cancelled_event_on_asyncio_cancellation(self, mock_supabase):
        ctx = self._make_ctx(mock_supabase)

        @pipeline_stage("normalizing")
        async def my_slow_job(ctx, pipeline_run_id):
            raise asyncio.CancelledError()

        with pytest.raises(asyncio.CancelledError):
            await my_slow_job(ctx, "run-123")

        events_chain = mock_supabase._events_chain
        calls = [c[0][0] for c in events_chain.insert.call_args_list]
        # started + cancelled
        assert calls[0]["status"] == "started"
        assert calls[1]["status"] == "cancelled"


class TestEnqueueAllInsights:
    async def test_enqueues_all_five_insight_jobs(self, mock_redis):
        job_ids = await enqueue_all_insights(mock_redis, "run-123")

        assert len(job_ids) == 5
        assert mock_redis.enqueue_job.call_count == 5

        # Verify each job has the correct deterministic ID
        expected_funcs = [
            "generate_patches",
            "generate_explanations",
            "generate_readiness",
            "generate_strategy",
            "generate_questions",
        ]
        for i, func_name in enumerate(expected_funcs):
            call_args = mock_redis.enqueue_job.call_args_list[i]
            assert call_args[0][0] == func_name
            assert call_args[0][1] == "run-123"
            assert call_args[1]["_job_id"] == f"run-123:{func_name}"
            assert job_ids[i] == f"run-123:{func_name}"


class TestTryCompleteInsights:
    async def test_completes_pipeline_when_all_five_done(self):
        """When all 5 insight stages are completed, pipeline should be marked done."""
        supabase = MagicMock()

        # Simulate all 5 stages completed
        events_chain = MagicMock()
        all_completed = [{"stage": s, "status": "completed"} for s in INSIGHT_STAGES]
        events_chain.execute = AsyncMock(return_value=MagicMock(data=all_completed))
        events_chain.eq = MagicMock(return_value=events_chain)
        events_chain.select = MagicMock(return_value=events_chain)
        events_chain.in_ = MagicMock(return_value=events_chain)

        # Pipeline runs update chain
        runs_chain = MagicMock()
        runs_chain.execute = AsyncMock(return_value=MagicMock(data=[]))
        runs_chain.eq = MagicMock(return_value=runs_chain)
        runs_chain.update = MagicMock(return_value=runs_chain)

        def table_router(name):
            if name == "pipeline_events":
                return events_chain
            if name == "pipeline_runs":
                return runs_chain
            return MagicMock()

        supabase.table = MagicMock(side_effect=table_router)

        result = await try_complete_insights(supabase, "run-123")

        assert result is True
        runs_chain.update.assert_called_once()
        update_data = runs_chain.update.call_args[0][0]
        assert update_data["status"] == "completed"
        assert "completed_at" in update_data

    async def test_returns_false_when_partial(self):
        """When only some stages completed, should return False without updating."""
        supabase = MagicMock()

        # Only 3 of 5 completed
        partial = [
            {"stage": "patching", "status": "completed"},
            {"stage": "explaining", "status": "completed"},
            {"stage": "readiness", "status": "completed"},
        ]
        events_chain = MagicMock()
        events_chain.execute = AsyncMock(return_value=MagicMock(data=partial))
        events_chain.eq = MagicMock(return_value=events_chain)
        events_chain.select = MagicMock(return_value=events_chain)
        events_chain.in_ = MagicMock(return_value=events_chain)

        runs_chain = MagicMock()
        runs_chain.update = MagicMock()

        def table_router(name):
            if name == "pipeline_events":
                return events_chain
            if name == "pipeline_runs":
                return runs_chain
            return MagicMock()

        supabase.table = MagicMock(side_effect=table_router)

        result = await try_complete_insights(supabase, "run-123")

        assert result is False
        runs_chain.update.assert_not_called()
