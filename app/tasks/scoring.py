import logging

from app.core.cache import LLMCache
from app.core.embeddings import EmbeddingClient
from app.core.llm import LLMClient
from app.core.pipeline import enqueue_all_insights, enqueue_next_insight, pipeline_stage
from app.services.scoring.service import ScoringService

logger = logging.getLogger(__name__)


@pipeline_stage("scoring")
async def score_match(ctx: dict, pipeline_run_id: str) -> dict:
    """arq task: Score a CV-JD match for a pipeline run."""
    supabase = ctx["supabase"]
    settings = ctx["settings"]
    redis = ctx["redis"]

    llm_client = LLMClient(api_key=settings.openrouter_api_key.get_secret_value())
    embedding_client = EmbeddingClient(api_key=settings.openrouter_api_key.get_secret_value())
    llm_cache = LLMCache(supabase=supabase, embedding_client=embedding_client)

    service = ScoringService(supabase, llm_client, embedding_client, llm_cache)
    result = await service.score(pipeline_run_id)

    # Read insight strategy and branch
    run_resp = (
        await supabase.table("pipeline_runs")
        .select("insight_strategy")
        .eq("id", pipeline_run_id)
        .execute()
    )
    strategy = run_resp.data[0].get("insight_strategy", "linear") if run_resp.data else "linear"

    if strategy == "parallel":
        await enqueue_all_insights(redis, pipeline_run_id)
    else:
        await enqueue_next_insight(redis, supabase, None, pipeline_run_id)

    return {
        "overall_score": result.scores.overall,
        "evidence_count": len(result.evidence),
    }
