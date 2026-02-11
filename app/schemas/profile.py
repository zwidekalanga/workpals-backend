from datetime import date

from pydantic import BaseModel


class UsageInfo(BaseModel):
    analyses_used: int
    analyses_limit: int
    period_start: date


class ProfileResponse(BaseModel):
    id: str
    full_name: str | None
    email: str
    subscription_tier: str
    usage: UsageInfo
