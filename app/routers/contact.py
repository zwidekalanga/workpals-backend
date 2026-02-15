import logging

from fastapi import APIRouter, Depends
from fastapi import Request as FastAPIRequest
from fastapi.responses import JSONResponse

from app.dependencies import get_settings
from app.schemas.contact import ContactRequest

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/contact", tags=["contact"])


@router.post("")
async def submit_contact(
    fastapi_request: FastAPIRequest,
    request: ContactRequest,
    settings=Depends(get_settings),
):
    """Store a contact form submission. No auth required."""
    from supabase._async.client import create_client

    try:
        supabase = await create_client(
            settings.supabase_url,
            settings.supabase_service_key.get_secret_value(),
        )

        await (
            supabase.table("contact_submissions")
            .insert(
                {
                    "name": request.name,
                    "email": request.email,
                    "phone": request.phone,
                    "message": request.message,
                }
            )
            .execute()
        )
    except Exception as exc:
        logger.error("Failed to store contact submission: %s", exc)
        return JSONResponse(
            status_code=503,
            content={"detail": "Service temporarily unavailable. Please try again later."},
        )

    logger.info("Contact form submission from %s", request.email)

    return {"status": "ok", "message": "Thank you for your message. We'll be in touch."}
