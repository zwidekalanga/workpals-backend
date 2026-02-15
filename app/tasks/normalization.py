import logging

from app.core.cache import LLMCache
from app.core.embeddings import EmbeddingClient
from app.core.llm import LLMClient
from app.core.pipeline import enqueue_next_stage, pipeline_stage, try_start_scoring
from app.services.normalization.service import NormalizationService

logger = logging.getLogger(__name__)


@pipeline_stage("normalizing")
async def normalize_jd(ctx: dict, pipeline_run_id: str) -> dict:
    """arq task: Normalize a JD for a pipeline run."""
    supabase = ctx["supabase"]
    settings = ctx["settings"]

    # Load pipeline run to get the JD's parsed_document_id
    run = (
        await supabase.table("pipeline_runs")
        .select("jd_upload_id")
        .eq("id", pipeline_run_id)
        .execute()
    )
    if not run.data:
        raise ValueError(f"Pipeline run {pipeline_run_id} not found")

    jd_upload_id = run.data[0]["jd_upload_id"]

    # Find the parsed document for this upload
    parsed = (
        await supabase.table("parsed_documents")
        .select("id")
        .eq("upload_id", jd_upload_id)
        .execute()
    )
    if not parsed.data:
        raise ValueError(f"No parsed document found for upload {jd_upload_id}")

    parsed_document_id = parsed.data[0]["id"]

    # Create clients
    llm_client = LLMClient(api_key=settings.openrouter_api_key.get_secret_value())
    embedding_client = EmbeddingClient(api_key=settings.openrouter_api_key.get_secret_value())
    llm_cache = LLMCache(supabase=supabase, embedding_client=embedding_client)

    # Run normalization
    service = NormalizationService(
        supabase=supabase,
        llm_client=llm_client,
        llm_cache=llm_cache,
    )
    result = await service.normalize(parsed_document_id, pipeline_run_id)

    # Chain to next stage (no graph edge — terminal for JD branch)
    redis = ctx["redis"]
    await enqueue_next_stage(redis, "normalize_jd", "jd", pipeline_run_id)

    # Fan-in: try to start scoring if CV branch is also done
    await try_start_scoring(supabase, redis, pipeline_run_id, calling_stage="normalizing")

    logger.info(
        "Normalized JD: parsed_doc=%s method=%s confidence=%.2f",
        parsed_document_id,
        result.detection_method,
        result.confidence_scores.overall,
    )

    return {
        "parsed_document_id": parsed_document_id,
        "detection_method": result.detection_method,
        "confidence": result.confidence_scores.overall,
    }
