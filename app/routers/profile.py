from datetime import UTC, date, datetime
from typing import Any, cast

from fastapi import APIRouter

from app.dependencies import CurrentUser, get_settings
from app.schemas.profile import ProfileResponse, UsageInfo
from app.tier_config import TIER_CONFIG

router = APIRouter(prefix="/api", tags=["profile"])
settings = get_settings()


@router.get("/profile", response_model=ProfileResponse)
async def get_profile(user: CurrentUser):
    """Get current user's profile with usage data."""
    from supabase._async.client import create_client

    supabase = await create_client(
        settings.supabase_url,
        settings.supabase_service_key.get_secret_value(),
    )

    # Fetch profile
    result = await supabase.table("profiles").select("*").eq("id", user.id).execute()
    if not result.data:
        # Profile should always exist (created by trigger), but handle gracefully
        profile_data: dict[str, Any] = {
            "id": user.id,
            "full_name": None,
            "subscription_tier": "free",
        }
    else:
        rows = cast("list[dict[str, Any]]", result.data)
        profile_data = rows[0]

    tier = cast("str", profile_data.get("subscription_tier", "free"))
    tier_config = TIER_CONFIG.get(tier, TIER_CONFIG["free"])

    # Get current period usage
    now = datetime.now(tz=UTC)
    period_start = date(now.year, now.month, 1)

    usage_result = (
        await supabase.table("usage_tracking")
        .select("analyses_used")
        .eq("user_id", user.id)
        .eq("period_start", period_start.isoformat())
        .execute()
    )

    analyses_used = 0
    if usage_result.data:
        usage_rows = cast("list[dict[str, Any]]", usage_result.data)
        analyses_used = cast("int", usage_rows[0]["analyses_used"])

    analyses_limit = tier_config["analyses_per_month"]
    if analyses_limit == -1:
        analyses_limit = 999999  # Represent unlimited as a large number

    return ProfileResponse(
        id=user.id,
        full_name=cast("str | None", profile_data.get("full_name")),
        email=user.email or "",
        subscription_tier=tier,
        usage=UsageInfo(
            analyses_used=analyses_used,
            analyses_limit=analyses_limit,
            period_start=period_start,
        ),
    )
