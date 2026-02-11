from functools import lru_cache
from typing import Annotated

from arq import ArqRedis
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from supabase import create_client

from app.config import Settings


@lru_cache
def get_settings() -> Settings:
    return Settings()


def get_arq_pool(request: Request) -> ArqRedis:
    return request.app.state.arq_pool


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(HTTPBearer()),
    settings: Settings = Depends(get_settings),
):
    """Validate Supabase JWT and return the authenticated user."""
    try:
        supabase = create_client(
            settings.supabase_url,
            settings.supabase_service_key.get_secret_value(),
        )
        user_response = supabase.auth.get_user(credentials.credentials)
        return user_response.user
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid or expired token")


ArqPool = Annotated[ArqRedis, Depends(get_arq_pool)]
CurrentUser = Annotated[object, Depends(get_current_user)]
