import logging
from typing import ClassVar

from supabase._async.client import AsyncClient as AsyncSupabaseClient
from supabase._async.client import create_client

from app.dependencies import get_settings
from app.tasks.cv_structure import detect_cv_structure
from app.tasks.insights import (
    generate_explanations,
    generate_patches,
    generate_questions,
    generate_readiness,
    generate_strategy,
)
from app.tasks.normalization import normalize_jd
from app.tasks.parsing import parse_cv_document, parse_document, parse_jd_document
from app.tasks.scoring import score_match

logger = logging.getLogger(__name__)
settings = get_settings()


async def on_startup(ctx: dict) -> None:
    logger.info("arq worker starting up")
    ctx["supabase"] = await create_client(
        settings.supabase_url,
        settings.supabase_service_key.get_secret_value(),
    )
    ctx["settings"] = settings


async def on_shutdown(ctx: dict) -> None:
    logger.info("arq worker shutting down")
    client: AsyncSupabaseClient | None = ctx.get("supabase")
    if client:
        await client.auth.sign_out()


class WorkerSettings:
    functions: ClassVar[list] = [
        parse_document,
        parse_jd_document,
        parse_cv_document,
        normalize_jd,
        detect_cv_structure,
        score_match,
        generate_patches,
        generate_explanations,
        generate_readiness,
        generate_strategy,
        generate_questions,
    ]
    redis_settings = settings.arq_redis_settings
    max_jobs = 5
    job_timeout = 600
    max_tries = 3
    keep_result = 86400
    allow_abort_jobs = True
    on_startup = on_startup
    on_shutdown = on_shutdown
