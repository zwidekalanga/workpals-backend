"""arq tasks for the 5 insight generation stages."""

import logging
from typing import Any

from app.core.llm import LLMClient
from app.core.pipeline import finish_insight_task, pipeline_stage
from app.services.insights.clarification_engine import ClarificationEngine
from app.services.insights.explanation_engine import ExplanationEngine
from app.services.insights.patch_engine import PatchEngine
from app.services.insights.questions_engine import QuestionsEngine
from app.services.insights.readiness_engine import ReadinessEngine
from app.services.insights.strategy_engine import StrategyEngine

logger = logging.getLogger(__name__)


async def _fetch_insight_context(supabase: Any, pipeline_run_id: str) -> dict[str, Any]:
    """Fetch all data needed for insight generation."""
    # Fetch match report
    report_resp = (
        await supabase.table("match_reports")
        .select("*")
        .eq("pipeline_run_id", pipeline_run_id)
        .execute()
    )
    if not report_resp.data:
        raise ValueError(f"No match report found for run {pipeline_run_id}")

    report = report_resp.data[0]

    # Fetch CV structure
    cv_resp = (
        await supabase.table("cv_structures")
        .select("parsed_data")
        .eq("pipeline_run_id", pipeline_run_id)
        .execute()
    )
    cv_structure = cv_resp.data[0]["parsed_data"] if cv_resp.data else {}

    # Fetch normalized JD summary
    jd_resp = (
        await supabase.table("normalized_jds")
        .select("ai_summary, clean_text")
        .eq("pipeline_run_id", pipeline_run_id)
        .execute()
    )
    jd_summary = ""
    if jd_resp.data:
        jd_row = jd_resp.data[0]
        ai_summary = (jd_row.get("ai_summary") or "").strip()
        jd_summary = ai_summary or jd_row.get("clean_text", "")

    context: dict[str, Any] = {
        "match_report_id": report["id"],
        "scores": report.get("scores", {}),
        "evidence": report.get("evidence", []),
        "cv_structure": cv_structure,
        "jd_summary": jd_summary,
    }

    # Include any previously generated insights
    if report.get("fix_patches"):
        context["fix_patches"] = report["fix_patches"]
    if report.get("explanations"):
        context["explanations"] = report["explanations"]
    if report.get("readiness_summary"):
        context["readiness_summary"] = report["readiness_summary"]
    if report.get("career_strategy"):
        context["career_strategy"] = report["career_strategy"]

    return context


async def _store_insight(
    supabase: Any, match_report_id: str, column: str, data: dict[str, Any]
) -> None:
    """Update a single JSONB column on the match report."""
    await supabase.table("match_reports").update({column: data}).eq("id", match_report_id).execute()


async def _build_clarification_context(supabase: Any, pipeline_run_id: str) -> dict[str, Any]:
    """Build context for clarification question generation from scoring data."""
    # Fetch match report for evidence (missing skills are in weak evidence items)
    report_resp = (
        await supabase.table("match_reports")
        .select("evidence, scores")
        .eq("pipeline_run_id", pipeline_run_id)
        .execute()
    )
    evidence = report_resp.data[0].get("evidence", []) if report_resp.data else []

    # Extract missing skills from evidence
    missing_skills = []
    for item in evidence:
        if item.get("category") == "skills" and item.get("strength") == "weak":
            claim = item.get("claim", "")
            if claim.startswith("Missing skill: "):
                missing_skills.append(claim.replace("Missing skill: ", ""))

    # Extract inferred skills from evidence
    inferred_skills = []
    for item in evidence:
        if item.get("category") == "skills" and "Inferred" in item.get("claim", ""):
            # Parse "Inferred Docker from Docker Swarm (confidence: 80%)"
            claim = item.get("claim", "")
            parts = claim.split(" from ")
            if len(parts) == 2:
                skill = parts[0].replace("Inferred ", "")
                inferred_skills.append({"skill": skill, "inferred_from": parts[1].split(" (")[0]})

    # Fetch CV structure for experience context
    cv_resp = (
        await supabase.table("cv_structures")
        .select("parsed_data")
        .eq("pipeline_run_id", pipeline_run_id)
        .execute()
    )
    cv_experience = []
    if cv_resp.data:
        cv_data = cv_resp.data[0].get("parsed_data", {})
        cv_experience = cv_data.get("experience", [])

    # Fetch JD skill tiers
    jd_resp = (
        await supabase.table("normalized_jds")
        .select("skill_clusters")
        .eq("pipeline_run_id", pipeline_run_id)
        .execute()
    )
    skill_tiers: dict[str, str] = {}
    if jd_resp.data:
        for cluster in jd_resp.data[0].get("skill_clusters", []):
            for skill in cluster.get("skills", []):
                skill_tiers[skill.get("name", "")] = skill.get("tier", "supporting")

    # Inferred skills are unverified — include them as askable alongside truly missing skills
    inferred_skill_names = {inf["skill"] for inf in inferred_skills}

    return {
        "missing_skills": missing_skills,
        "inferred_skill_names": inferred_skill_names,
        "cv_experience": cv_experience,
        "skill_tiers": skill_tiers,
        "inferred_skills": inferred_skills,
    }


@pipeline_stage("patching")
async def generate_patches(ctx: dict, pipeline_run_id: str) -> dict:
    """Generate CV improvement patches and clarification questions."""
    supabase = ctx["supabase"]
    settings = ctx["settings"]
    redis = ctx["redis"]

    llm_client = LLMClient(api_key=settings.openrouter_api_key.get_secret_value())
    context = await _fetch_insight_context(supabase, pipeline_run_id)

    engine = PatchEngine(llm_client)
    result = await engine.generate(context)

    await _store_insight(supabase, context["match_report_id"], "fix_patches", result)

    # Phase 5: Generate clarification questions from gap analysis
    clarification_count = 0
    try:
        clarification_context = await _build_clarification_context(supabase, pipeline_run_id)
        clarification_engine = ClarificationEngine()
        clarification_result = clarification_engine.generate(clarification_context)
        if clarification_result.questions:
            await _store_insight(
                supabase,
                context["match_report_id"],
                "clarification_questions",
                [q.model_dump() for q in clarification_result.questions],
            )
            clarification_count = len(clarification_result.questions)
    except Exception:
        logger.warning("Clarification generation failed for run %s", pipeline_run_id, exc_info=True)

    await finish_insight_task(redis, supabase, "generate_patches", pipeline_run_id)

    return {
        "patches_count": len(result.get("patches", [])),
        "clarification_count": clarification_count,
    }


@pipeline_stage("explaining")
async def generate_explanations(ctx: dict, pipeline_run_id: str) -> dict:
    """Generate per-category score explanations."""
    supabase = ctx["supabase"]
    settings = ctx["settings"]
    redis = ctx["redis"]

    llm_client = LLMClient(api_key=settings.openrouter_api_key.get_secret_value())
    context = await _fetch_insight_context(supabase, pipeline_run_id)

    engine = ExplanationEngine(llm_client)
    result = await engine.generate(context)

    await _store_insight(supabase, context["match_report_id"], "explanations", result)
    await finish_insight_task(redis, supabase, "generate_explanations", pipeline_run_id)

    return {"explanations_count": len(result.get("explanations", []))}


@pipeline_stage("readiness")
async def generate_readiness(ctx: dict, pipeline_run_id: str) -> dict:
    """Assess candidate readiness."""
    supabase = ctx["supabase"]
    settings = ctx["settings"]
    redis = ctx["redis"]

    llm_client = LLMClient(api_key=settings.openrouter_api_key.get_secret_value())
    context = await _fetch_insight_context(supabase, pipeline_run_id)

    engine = ReadinessEngine(llm_client)
    result = await engine.generate(context)

    await _store_insight(supabase, context["match_report_id"], "readiness_summary", result)
    await finish_insight_task(redis, supabase, "generate_readiness", pipeline_run_id)

    return {"readiness_level": result.get("readiness", {}).get("level", "unknown")}


@pipeline_stage("strategy")
async def generate_strategy(ctx: dict, pipeline_run_id: str) -> dict:
    """Generate career strategy recommendations."""
    supabase = ctx["supabase"]
    settings = ctx["settings"]
    redis = ctx["redis"]

    llm_client = LLMClient(api_key=settings.openrouter_api_key.get_secret_value())
    context = await _fetch_insight_context(supabase, pipeline_run_id)

    engine = StrategyEngine(llm_client)
    result = await engine.generate(context)

    await _store_insight(supabase, context["match_report_id"], "career_strategy", result)
    await finish_insight_task(redis, supabase, "generate_strategy", pipeline_run_id)

    return {
        "quick_wins": len(result.get("quick_wins", [])),
        "long_term": len(result.get("long_term", [])),
    }


@pipeline_stage("questions")
async def generate_questions(ctx: dict, pipeline_run_id: str) -> dict:
    """Predict interview questions."""
    supabase = ctx["supabase"]
    settings = ctx["settings"]
    redis = ctx["redis"]

    llm_client = LLMClient(api_key=settings.openrouter_api_key.get_secret_value())
    context = await _fetch_insight_context(supabase, pipeline_run_id)

    engine = QuestionsEngine(llm_client)
    result = await engine.generate(context)

    await _store_insight(supabase, context["match_report_id"], "hiring_questions", result)
    await finish_insight_task(redis, supabase, "generate_questions", pipeline_run_id)

    return {"questions_count": len(result.get("questions", []))}
