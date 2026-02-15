import logging
from typing import Any, cast

from fastapi import APIRouter, HTTPException

from app.dependencies import ArqPool, CurrentUser, get_settings
from app.schemas.upload import (
    UploadListResponse,
    UploadNotification,
    UploadResponse,
    UploadStatusResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["uploads"])
settings = get_settings()


@router.post("/upload", response_model=UploadResponse)
async def create_upload(
    body: UploadNotification,
    user: CurrentUser,
    arq_pool: ArqPool,
):
    """Receive upload notification, create DB record, enqueue parse job."""
    from supabase._async.client import create_client

    supabase = await create_client(
        settings.supabase_url,
        settings.supabase_service_key.get_secret_value(),
    )

    # Map MIME-friendly file_type to DB value
    file_type_map = {"pdf": "pdf", "docx": "docx", "txt": "txt"}
    db_file_type = file_type_map.get(body.file_type, body.file_type)

    user_id = cast("str", user.id)

    # Insert upload record
    result = (
        await supabase.table("uploads")
        .insert(
            {
                "user_id": user_id,
                "file_name": body.file_name,
                "file_type": db_file_type,
                "file_size_bytes": body.file_size,
                "storage_path": body.storage_path,
                "upload_type": body.upload_type,
                "status": "pending",
            }
        )
        .execute()
    )

    rows = cast("list[dict[str, Any]]", result.data)
    upload_id = cast("str", rows[0]["id"])

    # Enqueue parse job
    await arq_pool.enqueue_job("parse_document", upload_id)
    logger.info("Enqueued parse job for upload %s", upload_id)

    return UploadResponse(
        upload_id=upload_id,
        status="pending",
        storage_path=body.storage_path,
    )


@router.delete("/upload/{upload_id}")
async def delete_upload(upload_id: str, user: CurrentUser):
    """Delete an upload record and its storage file."""
    from supabase._async.client import create_client

    supabase = await create_client(
        settings.supabase_url,
        settings.supabase_service_key.get_secret_value(),
    )

    # Fetch upload (RLS ensures ownership via service role — verify manually)
    result = await supabase.table("uploads").select("*").eq("id", upload_id).execute()
    if not result.data:
        raise HTTPException(status_code=404, detail="Upload not found")

    rows = cast("list[dict[str, Any]]", result.data)
    upload = rows[0]
    if upload["user_id"] != cast("str", user.id):
        raise HTTPException(status_code=403, detail="Not authorized")

    # Delete from storage
    try:
        await supabase.storage.from_("documents").remove([upload["storage_path"]])
    except Exception:
        logger.warning("Failed to delete storage file: %s", upload["storage_path"])

    # Delete from DB (cascades to parsed_documents)
    await supabase.table("uploads").delete().eq("id", upload_id).execute()

    return {"detail": "Upload deleted"}


@router.get("/upload/{upload_id}/status", response_model=UploadStatusResponse)
async def get_upload_status(upload_id: str, user: CurrentUser):
    """Check parse status for an upload."""
    from supabase._async.client import create_client

    supabase = await create_client(
        settings.supabase_url,
        settings.supabase_service_key.get_secret_value(),
    )

    result = await supabase.table("uploads").select("*").eq("id", upload_id).execute()
    if not result.data:
        raise HTTPException(status_code=404, detail="Upload not found")

    rows = cast("list[dict[str, Any]]", result.data)
    upload = rows[0]
    if upload["user_id"] != cast("str", user.id):
        raise HTTPException(status_code=403, detail="Not authorized")

    response = UploadStatusResponse(
        upload_id=upload_id,
        status=cast("str", upload["status"]),
    )

    # If parsed, include parsed document details
    if upload["status"] in ("parsed", "failed"):
        parsed = (
            await supabase.table("parsed_documents")
            .select("*")
            .eq("upload_id", upload_id)
            .execute()
        )
        if parsed.data:
            parsed_rows = cast("list[dict[str, Any]]", parsed.data)
            doc = parsed_rows[0]
            response.word_count = doc.get("word_count")
            response.page_count = doc.get("page_count")
            response.quality_score = doc.get("parse_quality_score")
            response.error = doc.get("error_message")

    return response


@router.get("/uploads", response_model=UploadListResponse)
async def list_uploads(user: CurrentUser):
    """List all uploads for the current user."""
    from supabase._async.client import create_client

    supabase = await create_client(
        settings.supabase_url,
        settings.supabase_service_key.get_secret_value(),
    )

    result = (
        await supabase.table("uploads")
        .select("id, file_name, file_type, upload_type, status, created_at")
        .eq("user_id", cast("str", user.id))
        .order("created_at", desc=True)
        .execute()
    )

    return UploadListResponse(uploads=cast("list[Any]", result.data))
