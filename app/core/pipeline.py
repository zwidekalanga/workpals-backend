import asyncio
import logging
import time
from collections.abc import Callable, Coroutine
from datetime import UTC, datetime
from functools import wraps
from typing import Any
from typing import cast as typing_cast

logger = logging.getLogger(__name__)


async def _decrement_usage(supabase: Any, user_id: str) -> None:
    """Decrement the usage counter for the current billing period. Best-effort."""
    from datetime import date

    now = datetime.now(tz=UTC)
    period_start = date(now.year, now.month, 1)

    try:
        usage_resp = (
            await supabase.table("usage_tracking")
            .select("analyses_used")
            .eq("user_id", user_id)
            .eq("period_start", period_start.isoformat())
            .execute()
        )
        usage_rows = typing_cast("list[dict[str, Any]]", usage_resp.data) if usage_resp.data else []
        if usage_rows:
            current = typing_cast("int", usage_rows[0]["analyses_used"])
            await (
                supabase.table("usage_tracking")
                .update({"analyses_used": max(current - 1, 0)})
                .eq("user_id", user_id)
                .eq("period_start", period_start.isoformat())
                .execute()
            )
    except Exception:
        logger.warning("Failed to decrement usage for user=%s", user_id)


# Maps (current_stage, doc_type) → next arq function name.
# If the key is absent, the pipeline is complete for that branch.
PIPELINE_GRAPH: dict[tuple[str, str], str] = {
    ("parse_document", "jd"): "normalize_jd",
    ("parse_document", "cv"): "detect_cv_structure",
    # Phase 3: scoring uses fan-in via try_start_scoring() instead of direct graph edges.
}


async def record_pipeline_event(
    supabase: Any,
    pipeline_run_id: str,
    stage: str,
    status: str,
    *,
    job_id: str | None = None,
    job_try: int | None = None,
    error: str | None = None,
    metadata: dict | None = None,
) -> None:
    """Insert a row into pipeline_events for Supabase Realtime broadcast."""
    row = {
        "pipeline_run_id": pipeline_run_id,
        "stage": stage,
        "status": status,
        "metadata": metadata or {},
    }
    if job_id is not None:
        row["job_id"] = job_id
    if job_try is not None:
        row["job_try"] = job_try
    if error is not None:
        row["error"] = error

    try:
        await supabase.table("pipeline_events").insert(row).execute()
    except Exception:
        logger.exception(
            "Failed to record pipeline event: run=%s stage=%s status=%s",
            pipeline_run_id,
            stage,
            status,
        )


async def enqueue_next_stage(
    redis: Any,
    current_stage: str,
    doc_type: str,
    pipeline_run_id: str,
) -> str | None:
    """Determine and enqueue the next pipeline stage.

    Returns the next job_id if a stage was enqueued, or None if the pipeline
    is complete for this branch.
    """
    next_func = PIPELINE_GRAPH.get((current_stage, doc_type))
    if next_func is None:
        logger.info(
            "Pipeline complete for branch: stage=%s doc_type=%s run=%s",
            current_stage,
            doc_type,
            pipeline_run_id,
        )
        return None

    # Deterministic job_id prevents duplicate downstream jobs on upstream retries
    job_id = f"{pipeline_run_id}:{next_func}"

    job = await redis.enqueue_job(
        next_func,
        pipeline_run_id,
        _job_id=job_id,
    )

    logger.info(
        "Enqueued next stage: %s (job_id=%s) for run=%s",
        next_func,
        job.job_id if job else job_id,
        pipeline_run_id,
    )

    return job_id


async def try_start_scoring(
    supabase: Any,
    redis: Any,
    pipeline_run_id: str,
    *,
    calling_stage: str | None = None,
) -> str | None:
    """Attempt to enqueue score_match. Only succeeds if both branches completed.

    Both normalize_jd and detect_cv_structure call this after their enqueue_next_stage().
    The deterministic _job_id ensures arq deduplicates if both call simultaneously.

    The calling_stage parameter is required because the @pipeline_stage decorator
    records the "completed" event AFTER the task function returns, so the calling
    task's own completion is not yet visible in the DB at the time of this query.
    """
    events = (
        await supabase.table("pipeline_events")
        .select("stage, status")
        .eq("pipeline_run_id", pipeline_run_id)
        .in_("stage", ["normalizing", "structuring"])
        .eq("status", "completed")
        .execute()
    )

    completed_stages = {e["stage"] for e in (events.data or [])}
    if calling_stage:
        completed_stages.add(calling_stage)
    if "normalizing" in completed_stages and "structuring" in completed_stages:
        job_id = f"{pipeline_run_id}:score_match"
        await redis.enqueue_job("score_match", pipeline_run_id, _job_id=job_id)
        logger.info("Fan-in: enqueued score_match for run=%s", pipeline_run_id)
        return job_id

    logger.info(
        "Fan-in: waiting for sibling branch (completed=%s) run=%s",
        completed_stages,
        pipeline_run_id,
    )
    return None


INSIGHT_CHAIN: list[tuple[str, str]] = [
    ("patching", "generate_patches"),
    ("explaining", "generate_explanations"),
    ("readiness", "generate_readiness"),
    ("strategy", "generate_strategy"),
    ("questions", "generate_questions"),
]


async def enqueue_next_insight(
    redis: Any,
    supabase: Any,
    current_func: str | None,
    pipeline_run_id: str,
) -> str | None:
    """Enqueue the next insight stage in the linear chain.

    - current_func=None: start the chain (enqueue generate_patches)
    - current_func is last in chain: mark pipeline completed
    - Otherwise: enqueue the next stage
    """
    func_names = [func for _, func in INSIGHT_CHAIN]

    if current_func is None:
        next_func = func_names[0]
    else:
        try:
            idx = func_names.index(current_func)
        except ValueError:
            logger.error("Unknown insight function: %s", current_func)
            return None

        if idx >= len(func_names) - 1:
            # Last stage — mark pipeline completed
            await (
                supabase.table("pipeline_runs")
                .update(
                    {
                        "status": "completed",
                        "completed_at": datetime.now(tz=UTC).isoformat(),
                    }
                )
                .eq("id", pipeline_run_id)
                .execute()
            )
            logger.info("Insight chain complete, pipeline done: run=%s", pipeline_run_id)
            return None

        next_func = func_names[idx + 1]

    job_id = f"{pipeline_run_id}:{next_func}"
    job = await redis.enqueue_job(next_func, pipeline_run_id, _job_id=job_id)

    logger.info(
        "Insight chain: enqueued %s (job_id=%s) for run=%s",
        next_func,
        job.job_id if job else job_id,
        pipeline_run_id,
    )

    return job_id


INSIGHT_STAGES = {"patching", "explaining", "readiness", "strategy", "questions"}


async def enqueue_all_insights(redis: Any, pipeline_run_id: str) -> list[str]:
    """Fan-out: enqueue all 5 insight tasks simultaneously."""
    job_ids = []
    for _, func_name in INSIGHT_CHAIN:
        job_id = f"{pipeline_run_id}:{func_name}"
        await redis.enqueue_job(func_name, pipeline_run_id, _job_id=job_id)
        job_ids.append(job_id)
    logger.info("Fan-out: enqueued all insights for run=%s", pipeline_run_id)
    return job_ids


async def try_complete_insights(supabase: Any, pipeline_run_id: str) -> bool:
    """Check if all insight stages completed. If so, mark pipeline done."""
    events = (
        await supabase.table("pipeline_events")
        .select("stage, status")
        .eq("pipeline_run_id", pipeline_run_id)
        .in_("stage", list(INSIGHT_STAGES))
        .eq("status", "completed")
        .execute()
    )
    completed = {e["stage"] for e in (events.data or [])}
    if completed >= INSIGHT_STAGES:
        await (
            supabase.table("pipeline_runs")
            .update(
                {
                    "status": "completed",
                    "completed_at": datetime.now(tz=UTC).isoformat(),
                }
            )
            .eq("id", pipeline_run_id)
            .execute()
        )
        logger.info("Parallel insights complete, pipeline done: run=%s", pipeline_run_id)
        return True

    logger.info(
        "Parallel fan-in: %d/%d insights complete for run=%s",
        len(completed),
        len(INSIGHT_STAGES),
        pipeline_run_id,
    )
    return False


async def finish_insight_task(
    redis: Any,
    supabase: Any,
    current_func: str,
    pipeline_run_id: str,
) -> None:
    """End-of-insight-task routing: respects linear vs parallel strategy."""
    run_resp = (
        await supabase.table("pipeline_runs")
        .select("insight_strategy")
        .eq("id", pipeline_run_id)
        .execute()
    )
    strategy = run_resp.data[0].get("insight_strategy", "linear") if run_resp.data else "linear"

    if strategy == "parallel":
        await try_complete_insights(supabase, pipeline_run_id)
    else:
        await enqueue_next_insight(redis, supabase, current_func, pipeline_run_id)


def pipeline_stage(stage_name: str) -> Callable:
    """Decorator: automatic pipeline event tracking for arq jobs.

    Wraps an arq job handler with:
    1. Check if pipeline is cancelled before executing
    2. Record 'started' event
    3. Execute handler
    4. Record 'completed' event with duration metadata
    5. On exception: record 'failed' event, update pipeline_runs.status on final attempt
    6. On asyncio.CancelledError: record 'cancelled' event
    """

    def decorator(
        func: Callable[..., Coroutine[Any, Any, dict]],
    ) -> Callable[..., Coroutine[Any, Any, dict]]:
        @wraps(func)
        async def wrapper(ctx: dict, pipeline_run_id: str, *args: Any, **kwargs: Any) -> dict:
            supabase = ctx["supabase"]
            job_try = ctx.get("job_try", 1)
            job_id = ctx.get("job_id")

            # 1. Check if pipeline is cancelled before executing
            run_response = (
                await supabase.table("pipeline_runs")
                .select("status, user_id")
                .eq("id", pipeline_run_id)
                .execute()
            )
            if run_response.data and run_response.data[0]["status"] == "cancelled":
                logger.info(
                    "Pipeline cancelled, skipping stage=%s run=%s",
                    stage_name,
                    pipeline_run_id,
                )
                await record_pipeline_event(
                    supabase,
                    pipeline_run_id,
                    stage_name,
                    "cancelled",
                    job_id=job_id,
                    job_try=job_try,
                )
                return {"status": "cancelled", "stage": stage_name}

            # 2. Record 'started' event
            await record_pipeline_event(
                supabase,
                pipeline_run_id,
                stage_name,
                "started",
                job_id=job_id,
                job_try=job_try,
            )

            start = time.monotonic()

            try:
                # 3. Execute handler
                result = await func(ctx, pipeline_run_id, *args, **kwargs)

                # 4. Record 'completed' event
                duration_ms = int((time.monotonic() - start) * 1000)
                await record_pipeline_event(
                    supabase,
                    pipeline_run_id,
                    stage_name,
                    "completed",
                    job_id=job_id,
                    job_try=job_try,
                    metadata={"duration_ms": duration_ms},
                )

                return result

            except asyncio.CancelledError:
                # 6. On cancellation: record 'cancelled' event
                await record_pipeline_event(
                    supabase,
                    pipeline_run_id,
                    stage_name,
                    "cancelled",
                    job_id=job_id,
                    job_try=job_try,
                )
                raise

            except Exception as e:
                # 5. On exception: record 'failed' event
                duration_ms = int((time.monotonic() - start) * 1000)
                await record_pipeline_event(
                    supabase,
                    pipeline_run_id,
                    stage_name,
                    "failed",
                    job_id=job_id,
                    job_try=job_try,
                    error=str(e),
                    metadata={"duration_ms": duration_ms},
                )

                # Update pipeline_runs.status on final attempt (max_tries=3)
                max_tries = ctx.get("max_tries", 3)
                if job_try >= max_tries:
                    try:
                        await (
                            supabase.table("pipeline_runs")
                            .update(
                                {
                                    "status": "failed",
                                    "error": f"{stage_name}: {e}",
                                }
                            )
                            .eq("id", pipeline_run_id)
                            .execute()
                        )
                        # Decrement usage — pipeline failed permanently
                        run_user_id = (
                            run_response.data[0].get("user_id") if run_response.data else None
                        )
                        if run_user_id:
                            await _decrement_usage(supabase, run_user_id)
                    except Exception:
                        logger.exception(
                            "Failed to update pipeline_runs status for run=%s",
                            pipeline_run_id,
                        )

                raise

        return wrapper

    return decorator
