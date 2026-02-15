import logging
import time

from app.core.pipeline import enqueue_next_stage, pipeline_stage
from app.services.parsing.exceptions import ParsingError
from app.services.parsing.service import ParsingService

logger = logging.getLogger(__name__)


async def parse_document(ctx: dict, upload_id: str) -> dict:
    """arq task: download, parse, and score a document.

    This is the Phase 1 entry point (no pipeline awareness).
    For pipeline-aware parsing, use parse_jd_document or parse_cv_document.
    """
    supabase = ctx["supabase"]
    return await _parse_upload(supabase, upload_id)


@pipeline_stage("parsing_jd")
async def parse_jd_document(ctx: dict, pipeline_run_id: str) -> dict:
    """arq task: Parse JD document within pipeline."""
    supabase = ctx["supabase"]

    # Look up jd_upload_id from pipeline_runs
    run = (
        await supabase.table("pipeline_runs")
        .select("jd_upload_id")
        .eq("id", pipeline_run_id)
        .execute()
    )
    if not run.data:
        raise ValueError(f"Pipeline run {pipeline_run_id} not found")

    upload_id = run.data[0]["jd_upload_id"]
    result = await _parse_upload(supabase, upload_id)

    # Chain to next stage
    redis = ctx["redis"]
    await enqueue_next_stage(redis, "parse_document", "jd", pipeline_run_id)

    return result


@pipeline_stage("parsing_cv")
async def parse_cv_document(ctx: dict, pipeline_run_id: str) -> dict:
    """arq task: Parse CV document within pipeline."""
    supabase = ctx["supabase"]

    # Look up cv_upload_id from pipeline_runs
    run = (
        await supabase.table("pipeline_runs")
        .select("cv_upload_id")
        .eq("id", pipeline_run_id)
        .execute()
    )
    if not run.data:
        raise ValueError(f"Pipeline run {pipeline_run_id} not found")

    upload_id = run.data[0]["cv_upload_id"]
    result = await _parse_upload(supabase, upload_id)

    # Chain to next stage
    redis = ctx["redis"]
    await enqueue_next_stage(redis, "parse_document", "cv", pipeline_run_id)

    return result


async def _parse_upload(supabase, upload_id: str) -> dict:
    """Shared parsing logic: download, parse, score, store."""
    try:
        # 1. Update status to 'parsing'
        await supabase.table("uploads").update({"status": "parsing"}).eq("id", upload_id).execute()

        # 2. Fetch upload record
        response = await supabase.table("uploads").select("*").eq("id", upload_id).execute()
        if not response.data:
            raise ValueError(f"Upload {upload_id} not found")

        upload = response.data[0]
        storage_path = upload["storage_path"]
        file_name = upload["file_name"]

        # 3. Parse the file
        service = ParsingService(supabase)
        start = time.monotonic()
        output = await service.parse_file(storage_path, file_name)
        duration_ms = int((time.monotonic() - start) * 1000)

        # 4. Insert parsed document
        await (
            supabase.table("parsed_documents")
            .insert(
                {
                    "upload_id": upload_id,
                    "extracted_text": output.result.text,
                    "word_count": output.result.word_count,
                    "page_count": output.result.page_count,
                    "parse_quality_score": output.quality.overall,
                    "parsing_duration_ms": duration_ms,
                }
            )
            .execute()
        )

        # 5. Update status to 'parsed'
        await supabase.table("uploads").update({"status": "parsed"}).eq("id", upload_id).execute()

        logger.info(
            "Parsed upload %s: %d words, quality=%.2f, %dms",
            upload_id,
            output.result.word_count,
            output.quality.overall,
            duration_ms,
        )

        return {
            "upload_id": upload_id,
            "status": "parsed",
            "word_count": output.result.word_count,
            "quality_score": output.quality.overall,
        }

    except ParsingError as e:
        logger.error("Parsing failed for upload %s: %s", upload_id, e)
        await _mark_failed(supabase, upload_id, str(e))
        raise

    except Exception as e:
        logger.error("Unexpected error parsing upload %s: %s", upload_id, e)
        await _mark_failed(supabase, upload_id, str(e))
        raise


async def _mark_failed(supabase, upload_id: str, error_message: str) -> None:
    """Mark an upload as failed and store the error."""
    try:
        await supabase.table("uploads").update({"status": "failed"}).eq("id", upload_id).execute()
        await (
            supabase.table("parsed_documents")
            .insert(
                {
                    "upload_id": upload_id,
                    "error_message": error_message,
                }
            )
            .execute()
        )
    except Exception:
        logger.exception("Failed to mark upload %s as failed", upload_id)
