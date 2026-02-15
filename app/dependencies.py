from functools import lru_cache
from typing import Annotated

from arq import ArqRedis
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from supabase_auth.types import User

from app.config import Settings
from app.core.cache import LLMCache
from app.core.embeddings import EmbeddingClient
from app.core.llm import LLMClient
from supabase import create_client


@lru_cache
def get_settings() -> Settings:
    return Settings()


def get_arq_pool(request: Request) -> ArqRedis:
    return request.app.state.arq_pool


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(HTTPBearer()),
    settings: Settings = Depends(get_settings),
) -> User:
    """Validate Supabase JWT and return the authenticated user."""
    try:
        supabase = create_client(
            settings.supabase_url,
            settings.supabase_service_key.get_secret_value(),
        )
        user_response = supabase.auth.get_user(credentials.credentials)
        if user_response is None or user_response.user is None:
            raise HTTPException(status_code=401, detail="Invalid or expired token")
        return user_response.user
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid or expired token") from None


def get_llm_client(settings: Settings = Depends(get_settings)) -> LLMClient:
    """Create an LLM client configured with the OpenRouter API key."""
    return LLMClient(api_key=settings.openrouter_api_key.get_secret_value())


def get_llm_cache(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> LLMCache:
    """Create an LLM cache using Supabase and the embedding client."""
    supabase = request.app.state.supabase
    embedding_client = EmbeddingClient(api_key=settings.openrouter_api_key.get_secret_value())
    return LLMCache(supabase=supabase, embedding_client=embedding_client)


def get_embedding_client(settings: Settings = Depends(get_settings)) -> EmbeddingClient:
    """Create an embedding client configured with the OpenRouter API key."""
    return EmbeddingClient(api_key=settings.openrouter_api_key.get_secret_value())


ArqPool = Annotated[ArqRedis, Depends(get_arq_pool)]
CurrentUser = Annotated[User, Depends(get_current_user)]
LLM = Annotated[LLMClient, Depends(get_llm_client)]
Embeddings = Annotated[EmbeddingClient, Depends(get_embedding_client)]
Cache = Annotated[LLMCache, Depends(get_llm_cache)]
