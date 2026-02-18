import logging
import secrets
from typing import Any, cast

from fastapi import APIRouter, Depends, HTTPException

from app.dependencies import ArqPool, CurrentUser, get_settings
from app.schemas.analysis import (
    AnalysisRequest,
    AnalysisResponse,
    AnalysisStatusResponse,
    ApplyFixRequest,
    ClarifyRequest,
    MatchReportResponse,
    PipelineEventResponse,
    ReportSummaryResponse,
)
from app.tier_config import TIER_CONFIG

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/analyze", tags=["analysis"])


async def resolve_pipeline_run(identifier: str, supabase: Any) -> dict[str, Any]:
    """Resolve a pipeline run by UUID or short_id. Returns the row dict or raises 404."""
    # Try UUID first (36-char format with hyphens)
    is_uuid = len(identifier) == 36 and identifier.count("-") == 4
    if is_uuid:
        resp = await supabase.table("pipeline_runs").select("*").eq("id", identifier).execute()
    else:
        resp = (
            await supabase.table("pipeline_runs").select("*").eq("short_id", identifier).execute()
        )

    rows = cast("list[dict[str, Any]]", resp.data) if resp.data else []
    if not rows:
        raise HTTPException(status_code=404, detail="Pipeline run not found")
    return rows[0]


async def _decrement_usage(supabase: Any, user_id: str) -> None:
    """Decrement the usage counter for the current billing period. Best-effort."""
    from datetime import UTC, date, datetime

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
        usage_rows = cast("list[dict[str, Any]]", usage_resp.data) if usage_resp.data else []
        if usage_rows:
            current = cast("int", usage_rows[0]["analyses_used"])
            await (
                supabase.table("usage_tracking")
                .update({"analyses_used": max(current - 1, 0)})
                .eq("user_id", user_id)
                .eq("period_start", period_start.isoformat())
                .execute()
            )
    except Exception:
        logger.warning("Failed to decrement usage for user=%s", user_id)


@router.get("/reports", response_model=list[ReportSummaryResponse])
async def list_reports(
    current_user: CurrentUser,
    settings=Depends(get_settings),
):
    """List all analysis reports for the current user."""
    from supabase._async.client import create_client

    supabase = await create_client(
        settings.supabase_url,
        settings.supabase_service_key.get_secret_value(),
    )

    user_id = current_user.id

    # Fetch pipeline runs for this user
    runs_resp = (
        await supabase.table("pipeline_runs")
        .select("id, short_id, status, cv_upload_id, jd_upload_id, created_at")
        .eq("user_id", user_id)
        .order("created_at", desc=True)
        .execute()
    )

    run_rows = cast("list[dict[str, Any]]", runs_resp.data) if runs_resp.data else []
    if not run_rows:
        return []

    # Collect upload IDs to fetch file names
    upload_ids = set()
    for run in run_rows:
        upload_ids.add(run["cv_upload_id"])
        upload_ids.add(run["jd_upload_id"])

    uploads_resp = (
        await supabase.table("uploads")
        .select("id, file_name")
        .in_("id", list(upload_ids))
        .execute()
    )
    upload_names: dict[str, str] = {}
    if uploads_resp.data:
        for u in cast("list[dict[str, Any]]", uploads_resp.data):
            upload_names[u["id"]] = u["file_name"]

    # Fetch overall scores from match_reports
    run_ids = [r["id"] for r in run_rows]
    reports_resp = (
        await supabase.table("match_reports")
        .select("pipeline_run_id, overall_score")
        .in_("pipeline_run_id", run_ids)
        .execute()
    )
    scores: dict[str, float] = {}
    if reports_resp.data:
        for r in cast("list[dict[str, Any]]", reports_resp.data):
            scores[r["pipeline_run_id"]] = r["overall_score"]

    results: list[ReportSummaryResponse] = []
    for run in run_rows:
        results.append(
            ReportSummaryResponse(
                pipeline_run_id=run["id"],
                short_id=run["short_id"],
                status=run["status"],
                overall_score=scores.get(run["id"]),
                cv_file_name=upload_names.get(run["cv_upload_id"], "Unknown"),
                jd_file_name=upload_names.get(run["jd_upload_id"], "Unknown"),
                created_at=run["created_at"],
            )
        )

    return results


@router.post("", response_model=AnalysisResponse)
async def start_analysis(
    request: AnalysisRequest,
    current_user: CurrentUser,
    redis: ArqPool,
    settings=Depends(get_settings),
):
    """Start a full analysis pipeline for a CV+JD pair."""
    from supabase._async.client import create_client

    supabase = await create_client(
        settings.supabase_url,
        settings.supabase_service_key.get_secret_value(),
    )

    user_id = current_user.id

    # 1. Validate both uploads exist and belong to the user
    cv_resp = (
        await supabase.table("uploads")
        .select("id, upload_type, user_id")
        .eq("id", request.cv_upload_id)
        .execute()
    )
    jd_resp = (
        await supabase.table("uploads")
        .select("id, upload_type, user_id")
        .eq("id", request.jd_upload_id)
        .execute()
    )

    if not cv_resp.data:
        raise HTTPException(status_code=404, detail="CV upload not found")
    if not jd_resp.data:
        raise HTTPException(status_code=404, detail="JD upload not found")

    cv_rows = cast("list[dict[str, Any]]", cv_resp.data)
    jd_rows = cast("list[dict[str, Any]]", jd_resp.data)
    cv_upload = cv_rows[0]
    jd_upload = jd_rows[0]

    if cv_upload["user_id"] != user_id or jd_upload["user_id"] != user_id:
        raise HTTPException(status_code=403, detail="Uploads do not belong to you")

    # 2. Validate upload types
    if cv_upload.get("upload_type") != "cv":
        raise HTTPException(status_code=400, detail="First upload must be a CV")
    if jd_upload.get("upload_type") != "jd":
        raise HTTPException(status_code=400, detail="Second upload must be a JD")

    # 3. Check usage quota (limit comes from tier config, not DB)
    profile_resp = (
        await supabase.table("profiles").select("subscription_tier").eq("id", user_id).execute()
    )
    tier = "free"
    if profile_resp.data:
        profile_rows = cast("list[dict[str, Any]]", profile_resp.data)
        tier = cast("str", profile_rows[0].get("subscription_tier", "free"))
    tier_config = TIER_CONFIG.get(tier, TIER_CONFIG["free"])
    analyses_limit = tier_config["analyses_per_month"]

    from datetime import UTC, date, datetime

    now = datetime.now(tz=UTC)
    period_start = date(now.year, now.month, 1)

    usage_resp = (
        await supabase.table("usage_tracking")
        .select("analyses_used")
        .eq("user_id", user_id)
        .eq("period_start", period_start.isoformat())
        .execute()
    )
    usage_rows = cast("list[dict[str, Any]]", usage_resp.data) if usage_resp.data else []
    if (
        usage_rows
        and analyses_limit != -1
        and cast("int", usage_rows[0]["analyses_used"]) >= analyses_limit
    ):
        raise HTTPException(status_code=403, detail="Analysis quota exceeded")

    # 4. Create pipeline_runs record
    short_id = secrets.token_urlsafe(8)
    run_resp = (
        await supabase.table("pipeline_runs")
        .insert(
            {
                "user_id": user_id,
                "cv_upload_id": request.cv_upload_id,
                "jd_upload_id": request.jd_upload_id,
                "status": "queued",
                "insight_strategy": request.insight_strategy or "linear",
                "short_id": short_id,
            }
        )
        .execute()
    )
    run_rows = cast("list[dict[str, Any]]", run_resp.data)
    pipeline_run_id = cast("str", run_rows[0]["id"])

    # 5. Enqueue pipeline-aware parse jobs for both documents
    await redis.enqueue_job(
        "parse_jd_document",
        pipeline_run_id,
        _job_id=f"{pipeline_run_id}:parse_jd",
    )
    await redis.enqueue_job(
        "parse_cv_document",
        pipeline_run_id,
        _job_id=f"{pipeline_run_id}:parse_cv",
    )

    # 6. Update status to processing
    await (
        supabase.table("pipeline_runs")
        .update({"status": "processing"})
        .eq("id", pipeline_run_id)
        .execute()
    )

    # 7. Increment usage counter (upsert: create row if first analysis this period)
    if usage_rows:
        await (
            supabase.table("usage_tracking")
            .update({"analyses_used": cast("int", usage_rows[0]["analyses_used"]) + 1})
            .eq("user_id", user_id)
            .eq("period_start", period_start.isoformat())
            .execute()
        )
    else:
        period_end = date(
            now.year + (1 if now.month == 12 else 0),
            (now.month % 12) + 1,
            1,
        )
        await (
            supabase.table("usage_tracking")
            .insert(
                {
                    "user_id": user_id,
                    "period_start": period_start.isoformat(),
                    "period_end": period_end.isoformat(),
                    "analyses_used": 1,
                }
            )
            .execute()
        )

    logger.info("Started analysis: run=%s user=%s", pipeline_run_id, user_id)

    return AnalysisResponse(pipeline_run_id=pipeline_run_id, short_id=short_id, status="processing")


@router.get("/{pipeline_run_id}", response_model=AnalysisStatusResponse)
async def get_analysis_status(
    pipeline_run_id: str,
    current_user: CurrentUser,
    settings=Depends(get_settings),
):
    """Get pipeline status and all events (Realtime fallback)."""
    from supabase._async.client import create_client

    supabase = await create_client(
        settings.supabase_url,
        settings.supabase_service_key.get_secret_value(),
    )

    run = await resolve_pipeline_run(pipeline_run_id, supabase)
    if run["user_id"] != current_user.id:
        raise HTTPException(status_code=403, detail="Not your pipeline run")

    real_id = cast("str", run["id"])

    # Fetch events
    events_resp = (
        await supabase.table("pipeline_events")
        .select("*")
        .eq("pipeline_run_id", real_id)
        .order("created_at")
        .execute()
    )

    event_rows = cast("list[dict[str, Any]]", events_resp.data) if events_resp.data else []
    events = [
        PipelineEventResponse(
            id=e["id"],
            stage=e["stage"],
            status=e["status"],
            error=e.get("error"),
            metadata=e.get("metadata", {}),
            created_at=e["created_at"],
        )
        for e in event_rows
    ]

    return AnalysisStatusResponse(
        pipeline_run_id=real_id,
        short_id=cast("str", run["short_id"]),
        status=cast("str", run["status"]),
        events=events,
        error=cast("str | None", run.get("error")),
    )


@router.post("/{pipeline_run_id}/cancel")
async def cancel_analysis(
    pipeline_run_id: str,
    current_user: CurrentUser,
    redis: ArqPool,
    settings=Depends(get_settings),
):
    """Cancel a running analysis pipeline."""
    from supabase._async.client import create_client

    supabase = await create_client(
        settings.supabase_url,
        settings.supabase_service_key.get_secret_value(),
    )

    run = await resolve_pipeline_run(pipeline_run_id, supabase)
    if run["user_id"] != current_user.id:
        raise HTTPException(status_code=403, detail="Not your pipeline run")
    if run["status"] != "processing":
        raise HTTPException(status_code=400, detail="Pipeline is not processing")

    real_id = cast("str", run["id"])

    # Set status to cancelled
    await (
        supabase.table("pipeline_runs").update({"status": "cancelled"}).eq("id", real_id).execute()
    )

    # Abort active arq jobs
    events_resp = (
        await supabase.table("pipeline_events")
        .select("job_id")
        .eq("pipeline_run_id", real_id)
        .eq("status", "started")
        .execute()
    )

    event_rows = cast("list[dict[str, Any]]", events_resp.data) if events_resp.data else []
    cancelled_jobs: list[Any] = []
    for event in event_rows:
        if event.get("job_id"):
            try:
                await redis.abort_job(event["job_id"])  # type: ignore[attr-defined]
                cancelled_jobs.append(event["job_id"])
            except Exception:
                logger.warning("Failed to abort job %s", event["job_id"])

    # Decrement usage counter
    await _decrement_usage(supabase, current_user.id)

    logger.info("Cancelled analysis: run=%s aborted_jobs=%s", real_id, cancelled_jobs)

    return {"status": "cancelled", "aborted_jobs": cancelled_jobs}


@router.post("/{pipeline_run_id}/retry")
async def retry_analysis(
    pipeline_run_id: str,
    current_user: CurrentUser,
    redis: ArqPool,
    settings=Depends(get_settings),
):
    """Retry a failed analysis from the failed stage."""
    from supabase._async.client import create_client

    supabase = await create_client(
        settings.supabase_url,
        settings.supabase_service_key.get_secret_value(),
    )

    run = await resolve_pipeline_run(pipeline_run_id, supabase)
    if run["user_id"] != current_user.id:
        raise HTTPException(status_code=403, detail="Not your pipeline run")
    if run["status"] != "failed":
        raise HTTPException(status_code=400, detail="Pipeline has not failed")

    real_id = cast("str", run["id"])

    # Find the failed stage
    events_resp = (
        await supabase.table("pipeline_events")
        .select("stage, job_id")
        .eq("pipeline_run_id", real_id)
        .eq("status", "failed")
        .order("created_at", desc=True)
        .execute()
    )

    if not events_resp.data:
        raise HTTPException(status_code=400, detail="No failed stage found")

    event_rows = cast("list[dict[str, Any]]", events_resp.data)
    failed_stage = cast("str", event_rows[0]["stage"])

    # Map stage to arq function name
    stage_to_function = {
        "parsing_jd": "parse_jd_document",
        "parsing_cv": "parse_cv_document",
        "normalizing": "normalize_jd",
        "structuring": "detect_cv_structure",
        "scoring": "score_match",
        "patching": "generate_patches",
        "explaining": "generate_explanations",
        "readiness": "generate_readiness",
        "strategy": "generate_strategy",
        "questions": "generate_questions",
    }

    func_name = stage_to_function.get(failed_stage)
    if not func_name:
        raise HTTPException(status_code=400, detail=f"Cannot retry stage: {failed_stage}")

    # Re-enqueue the failed stage
    job_id = f"{real_id}:{func_name}:retry"
    await redis.enqueue_job(func_name, real_id, _job_id=job_id)

    # Update status back to processing
    await (
        supabase.table("pipeline_runs")
        .update({"status": "processing", "error": None})
        .eq("id", real_id)
        .execute()
    )

    logger.info("Retrying analysis: run=%s stage=%s", real_id, failed_stage)

    return {"status": "processing", "retried_stage": failed_stage, "job_id": job_id}


@router.get("/{pipeline_run_id}/report", response_model=MatchReportResponse)
async def get_match_report(
    pipeline_run_id: str,
    current_user: CurrentUser,
    settings=Depends(get_settings),
):
    """Get the match report for a completed pipeline run."""
    from supabase._async.client import create_client

    supabase = await create_client(
        settings.supabase_url,
        settings.supabase_service_key.get_secret_value(),
    )

    run = await resolve_pipeline_run(pipeline_run_id, supabase)
    if run["user_id"] != current_user.id:
        raise HTTPException(status_code=403, detail="Not your pipeline run")

    real_id = cast("str", run["id"])

    # Fetch report
    report_resp = (
        await supabase.table("match_reports").select("*").eq("pipeline_run_id", real_id).execute()
    )
    if not report_resp.data:
        raise HTTPException(status_code=404, detail="Match report not found")

    report_rows = cast("list[dict[str, Any]]", report_resp.data)
    report = report_rows[0]

    return MatchReportResponse(
        pipeline_run_id=real_id,
        overall_score=report["overall_score"],
        scores=report["scores"],
        evidence=report["evidence"],
        fix_patches=report.get("fix_patches"),
        explanations=report.get("explanations"),
        readiness_summary=report.get("readiness_summary"),
        career_strategy=report.get("career_strategy"),
        hiring_questions=report.get("hiring_questions"),
        applied_patches=report.get("applied_patches") or [],
        clarification_questions=report.get("clarification_questions") or [],
        clarification_answers=report.get("clarification_answers"),
        pre_clarification_scores=report.get("pre_clarification_scores"),
        fit_assessment=report.get("fit_assessment"),
        created_at=report["created_at"],
    )


@router.post("/{pipeline_run_id}/apply-fix")
async def apply_fix(
    pipeline_run_id: str,
    request: ApplyFixRequest,
    current_user: CurrentUser,
    settings=Depends(get_settings),
):
    """Toggle a fix patch as applied/unapplied for a report."""
    from supabase._async.client import create_client

    supabase = await create_client(
        settings.supabase_url,
        settings.supabase_service_key.get_secret_value(),
    )

    run = await resolve_pipeline_run(pipeline_run_id, supabase)
    if run["user_id"] != current_user.id:
        raise HTTPException(status_code=403, detail="Not your pipeline run")

    real_id = cast("str", run["id"])

    # Fetch current report
    report_resp = (
        await supabase.table("match_reports")
        .select("id, applied_patches, fix_patches")
        .eq("pipeline_run_id", real_id)
        .execute()
    )
    if not report_resp.data:
        raise HTTPException(status_code=404, detail="Match report not found")

    report_rows = cast("list[dict[str, Any]]", report_resp.data)
    report = report_rows[0]

    # Validate patch index
    fix_patches = report.get("fix_patches") or {}
    patches_list = fix_patches.get("patches", [])
    if request.patch_index < 0 or request.patch_index >= len(patches_list):
        raise HTTPException(status_code=400, detail="Invalid patch index")

    # Toggle: add if not present, remove if present
    applied: list[int] = report.get("applied_patches") or []
    if request.patch_index in applied:
        applied = [p for p in applied if p != request.patch_index]
    else:
        applied.append(request.patch_index)
        applied.sort()

    # Rescore with applied patches (Phase 3 — zero LLM calls)
    from app.core.embeddings import EmbeddingClient
    from app.core.llm import LLMClient
    from app.services.scoring.service import ScoringService

    llm_client = LLMClient(api_key=settings.openrouter_api_key.get_secret_value())
    embedding_client = EmbeddingClient(api_key=settings.openrouter_api_key.get_secret_value())
    scoring_service = ScoringService(supabase, llm_client, embedding_client)

    try:
        new_scores = await scoring_service.rescore_skills(real_id, applied)
        scores_dict = new_scores.model_dump()
    except Exception:
        logger.warning("Rescore failed for run %s, scores unchanged", real_id)
        scores_dict = None

    # Update applied_patches and scores
    update_data: dict = {"applied_patches": applied}
    if scores_dict:
        update_data["scores"] = scores_dict
        update_data["overall_score"] = scores_dict["overall"]

    await supabase.table("match_reports").update(update_data).eq("id", report["id"]).execute()

    result: dict = {"applied_patches": applied}
    if scores_dict:
        result["scores"] = scores_dict
    return result


@router.post("/{pipeline_run_id}/clarify")
async def submit_clarification(
    pipeline_run_id: str,
    request: ClarifyRequest,
    current_user: CurrentUser,
    settings=Depends(get_settings),
):
    """Process clarification answers: rescore skills and generate fit assessment."""
    from supabase._async.client import create_client

    from app.core.embeddings import EmbeddingClient
    from app.core.llm import LLMClient
    from app.services.insights.clarification_engine import ClarificationEngine
    from app.services.scoring.schemas import MatchScores
    from app.services.scoring.service import ScoringService

    supabase = await create_client(
        settings.supabase_url,
        settings.supabase_service_key.get_secret_value(),
    )

    run = await resolve_pipeline_run(pipeline_run_id, supabase)
    if run["user_id"] != current_user.id:
        raise HTTPException(status_code=403, detail="Not your pipeline run")

    real_id = cast("str", run["id"])

    # Fetch current report
    report_resp = (
        await supabase.table("match_reports")
        .select("id, scores, overall_score, applied_patches, fix_patches, clarification_questions")
        .eq("pipeline_run_id", real_id)
        .execute()
    )
    if not report_resp.data:
        raise HTTPException(status_code=404, detail="Match report not found")

    report_rows = cast("list[dict[str, Any]]", report_resp.data)
    report = report_rows[0]
    pre_scores = report["scores"]

    # Classify answers into confirmed, partial, and gap skills
    confirmed_skills: list[str] = []
    confirmed_gaps: list[str] = []
    partial_skills: list[str] = []
    answers_data = [a.model_dump() for a in request.answers]

    for answer in request.answers:
        if answer.score_weight >= 0.7:
            confirmed_skills.append(answer.skill)
        elif answer.score_weight >= 0.3:
            partial_skills.append(answer.skill)
        else:
            confirmed_gaps.append(answer.skill)

    # Try rescore with applied patches first, fall back to current scores
    llm_client = LLMClient(api_key=settings.openrouter_api_key.get_secret_value())
    embedding_client = EmbeddingClient(api_key=settings.openrouter_api_key.get_secret_value())
    scoring_service = ScoringService(supabase, llm_client, embedding_client)

    applied = report.get("applied_patches") or []
    base_scores = MatchScores(**pre_scores)
    try:
        base_scores = await scoring_service.rescore_skills(real_id, applied)
    except Exception:
        logger.warning("Rescore failed for run %s, using existing scores as base", real_id)

    # Apply clarification boost independently of rescore success
    questions = report.get("clarification_questions") or []
    skill_boost = sum(a.score_weight for a in request.answers if a.score_weight > 0)
    if questions and skill_boost > 0:
        boost_factor = skill_boost / len(questions)
        # Blend: 80% base + 20% clarification boost
        boosted_skills = min(base_scores.skills * 0.8 + boost_factor * 100 * 0.2, 100.0)
        base_scores = MatchScores(
            overall=0,  # recalculated below
            skills=round(boosted_skills, 2),
            experience=base_scores.experience,
            seniority=base_scores.seniority,
            industry=base_scores.industry,
        )
        # Recalculate overall with default weights
        base_scores.overall = round(
            min(
                max(
                    base_scores.skills * 0.40
                    + base_scores.experience * 0.25
                    + base_scores.seniority * 0.20
                    + base_scores.industry * 0.15,
                    0.0,
                ),
                100.0,
            ),
            2,
        )

    scores_dict = base_scores.model_dump()

    # Check if primary skill is confirmed
    primary_matched = False
    questions = report.get("clarification_questions") or []
    for q in questions:
        if q.get("tier") == "primary" and q.get("skill") in confirmed_skills:
            primary_matched = True
            break

    # If no primary in questions, check original match
    if not primary_matched:
        primary_matched = scores_dict.get("skills", 0) >= 70

    # Generate fit assessment
    engine = ClarificationEngine()
    fit_assessment = engine.generate_fit_assessment(
        scores=MatchScores(**scores_dict),
        confirmed_skills=confirmed_skills,
        confirmed_gaps=confirmed_gaps,
        partial_skills=partial_skills,
        primary_matched=primary_matched,
    )

    # Update match report
    update_data = {
        "clarification_answers": answers_data,
        "pre_clarification_scores": pre_scores,
        "scores": scores_dict,
        "overall_score": scores_dict.get("overall", pre_scores.get("overall", 0)),
        "fit_assessment": fit_assessment.model_dump(),
    }

    await supabase.table("match_reports").update(update_data).eq("id", report["id"]).execute()

    return {
        "scores": scores_dict,
        "fit_assessment": fit_assessment.model_dump(),
        "pre_clarification_scores": pre_scores,
        "applied_patches": applied,
    }


@router.get("/{pipeline_run_id}/export-cv")
async def export_cv_pdf(
    pipeline_run_id: str,
    current_user: CurrentUser,
    settings=Depends(get_settings),
):
    """Export the CV with applied fixes as a PDF."""
    from fastapi.responses import StreamingResponse
    from supabase._async.client import create_client

    from app.services.export.pdf_builder import build_cv_pdf

    supabase = await create_client(
        settings.supabase_url,
        settings.supabase_service_key.get_secret_value(),
    )

    run = await resolve_pipeline_run(pipeline_run_id, supabase)
    if run["user_id"] != current_user.id:
        raise HTTPException(status_code=403, detail="Not your pipeline run")

    real_id = cast("str", run["id"])

    # Fetch report with patches and scores
    report_resp = (
        await supabase.table("match_reports")
        .select("fix_patches, applied_patches, scores")
        .eq("pipeline_run_id", real_id)
        .execute()
    )
    if not report_resp.data:
        raise HTTPException(status_code=404, detail="Match report not found")

    report_rows = cast("list[dict[str, Any]]", report_resp.data)
    report = report_rows[0]

    # Fetch CV text from parsed_documents and structure from cv_structures
    cv_text_resp = (
        await supabase.table("parsed_documents")
        .select("extracted_text")
        .eq("upload_id", run["cv_upload_id"])
        .execute()
    )
    cv_text = ""
    if cv_text_resp.data:
        cv_rows = cast("list[dict[str, Any]]", cv_text_resp.data)
        cv_text = cv_rows[0].get("extracted_text") or ""

    structured = None
    cv_struct_resp = (
        await supabase.table("cv_structures")
        .select("parsed_data")
        .eq("pipeline_run_id", real_id)
        .execute()
    )
    if cv_struct_resp.data:
        struct_rows = cast("list[dict[str, Any]]", cv_struct_resp.data)
        structured = struct_rows[0].get("parsed_data")

    # Fetch file name
    upload_resp = (
        await supabase.table("uploads").select("file_name").eq("id", run["cv_upload_id"]).execute()
    )
    file_name = "cv_export.pdf"
    if upload_resp.data:
        upload_rows = cast("list[dict[str, Any]]", upload_resp.data)
        base_name = upload_rows[0].get("file_name", "cv_export")
        # Replace extension with .pdf
        if "." in base_name:
            file_name = base_name.rsplit(".", 1)[0] + "_optimized.pdf"
        else:
            file_name = base_name + "_optimized.pdf"

    fix_patches = report.get("fix_patches") or {}
    applied_patches = report.get("applied_patches") or []
    report_scores = report.get("scores")

    pdf_bytes = build_cv_pdf(
        cv_text=cv_text,
        structured_content=structured,
        fix_patches=fix_patches,
        applied_patches=applied_patches,
        scores=report_scores,
    )

    return StreamingResponse(
        iter([pdf_bytes]),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{file_name}"'},
    )
