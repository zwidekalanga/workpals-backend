import logging

from app.core.llm import LLMClient
from app.core.pipeline import enqueue_next_stage, pipeline_stage, try_start_scoring
from app.services.cv_structure.service import CVStructureService

logger = logging.getLogger(__name__)


@pipeline_stage("structuring")
async def detect_cv_structure(ctx: dict, pipeline_run_id: str) -> dict:
    """arq task: Extract CV structure for a pipeline run."""
    supabase = ctx["supabase"]
    settings = ctx["settings"]

    # Load pipeline run to get the CV's parsed_document_id
    run = (
        await supabase.table("pipeline_runs")
        .select("cv_upload_id")
        .eq("id", pipeline_run_id)
        .execute()
    )
    if not run.data:
        raise ValueError(f"Pipeline run {pipeline_run_id} not found")

    cv_upload_id = run.data[0]["cv_upload_id"]

    # Find the parsed document for this upload
    parsed = (
        await supabase.table("parsed_documents")
        .select("id")
        .eq("upload_id", cv_upload_id)
        .execute()
    )
    if not parsed.data:
        raise ValueError(f"No parsed document found for upload {cv_upload_id}")

    parsed_document_id = parsed.data[0]["id"]

    # Create client and service
    llm_client = LLMClient(api_key=settings.openrouter_api_key.get_secret_value())
    service = CVStructureService(supabase=supabase, llm_client=llm_client)

    # Run extraction
    result = await service.detect_structure(parsed_document_id, pipeline_run_id)

    # Chain to next stage (no graph edge — terminal for CV branch)
    redis = ctx["redis"]
    await enqueue_next_stage(redis, "detect_cv_structure", "cv", pipeline_run_id)

    # Fan-in: try to start scoring if JD branch is also done
    await try_start_scoring(supabase, redis, pipeline_run_id, calling_stage="structuring")

    logger.info(
        "CV structure detected: parsed_doc=%s seniority=%s",
        parsed_document_id,
        result.seniority.inferred_level.value,
    )

    return {
        "parsed_document_id": parsed_document_id,
        "seniority": result.seniority.inferred_level.value,
        "skills_count": len(result.skills),
    }
