import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from arq import create_pool
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.dependencies import get_settings
from app.routers import analysis, contact, payments, profile, uploads

logger = logging.getLogger(__name__)
settings = get_settings()

limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Startup: create arq connection pool
    app.state.arq_pool = await create_pool(settings.arq_redis_settings)
    logger.info("arq connection pool created")
    yield
    # Shutdown: close arq connection pool
    await app.state.arq_pool.aclose()
    logger.info("arq connection pool closed")


app = FastAPI(title="Workpals API", version="0.1.0", lifespan=lifespan)
app.state.limiter = limiter


async def rate_limit_handler(request: Request, exc: RateLimitExceeded) -> Response:
    return Response(
        content='{"detail":"Rate limit exceeded. Please try again later."}',
        status_code=429,
        media_type="application/json",
    )


app.add_exception_handler(RateLimitExceeded, rate_limit_handler)  # type: ignore[arg-type]

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(uploads.router)
app.include_router(profile.router)
app.include_router(analysis.router)
app.include_router(payments.router)
app.include_router(contact.router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
