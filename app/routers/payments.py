import hashlib
import hmac
import logging
from typing import Any, cast

from fastapi import APIRouter, Depends, HTTPException, Request

from app.dependencies import CurrentUser, get_settings
from app.schemas.payments import CancelSubscriptionRequest, DevSwitchTierRequest, InitPaymentRequest
from app.services.paystack import PaystackClient, PaystackError
from app.tier_config import TIER_CONFIG

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/payments", tags=["payments"])


@router.post("/initialize")
async def initialize_payment(
    request: InitPaymentRequest,
    current_user: CurrentUser,
    settings=Depends(get_settings),
):
    """Initialize a Paystack transaction for a tier upgrade."""
    tier_config = TIER_CONFIG.get(request.tier_id)
    if not tier_config:
        raise HTTPException(status_code=400, detail="Invalid tier")

    if tier_config["price_cents"] == 0:
        raise HTTPException(status_code=400, detail="Cannot pay for the free tier")

    plan_code = tier_config.get("paystack_plan_code", "")
    secret_key = settings.paystack_secret_key.get_secret_value()
    if not secret_key:
        raise HTTPException(status_code=503, detail="Payment service not configured")

    client = PaystackClient(secret_key)

    try:
        data = await client.initialize_transaction(
            email=current_user.email or "",
            amount_kobo=tier_config["price_cents"] * 100,
            plan_code=plan_code or None,
            metadata={
                "user_id": str(current_user.id),
                "tier_id": request.tier_id,
            },
        )
    except PaystackError as e:
        logger.error("Paystack initialize error: %s", e)
        raise HTTPException(status_code=502, detail="Payment initialization failed") from e

    return {
        "authorization_url": data["authorization_url"],
        "reference": data["reference"],
        "access_code": data.get("access_code"),
    }


@router.get("/verify/{reference}")
async def verify_payment(
    reference: str,
    current_user: CurrentUser,
    settings=Depends(get_settings),
):
    """Verify a Paystack transaction after redirect."""
    from supabase._async.client import create_client

    secret_key = settings.paystack_secret_key.get_secret_value()
    if not secret_key:
        raise HTTPException(status_code=503, detail="Payment service not configured")

    client = PaystackClient(secret_key)

    try:
        data = await client.verify_transaction(reference)
    except PaystackError as e:
        logger.error("Paystack verify error: %s", e)
        raise HTTPException(status_code=502, detail="Payment verification failed") from e

    if data.get("status") != "success":
        return {"status": "failed", "message": "Payment was not successful"}

    # Extract tier from metadata
    metadata = data.get("metadata", {})
    tier_id = metadata.get("tier_id")
    user_id = metadata.get("user_id")

    if str(current_user.id) != user_id:
        raise HTTPException(status_code=403, detail="Payment does not belong to you")

    if tier_id and tier_id in TIER_CONFIG:
        supabase = await create_client(
            settings.supabase_url,
            settings.supabase_service_key.get_secret_value(),
        )

        # Update user's subscription tier
        await (
            supabase.table("profiles")
            .update(
                {
                    "subscription_tier": tier_id,
                    "subscription_status": "active",
                    "paystack_customer_code": data.get("customer", {}).get("customer_code"),
                }
            )
            .eq("id", str(current_user.id))
            .execute()
        )

        # Record payment event
        await (
            supabase.table("payment_events")
            .insert(
                {
                    "user_id": str(current_user.id),
                    "event_type": "payment.success",
                    "paystack_reference": reference,
                    "amount_kobo": data.get("amount", 0),
                    "tier_id": tier_id,
                    "metadata": {"channel": data.get("channel"), "currency": data.get("currency")},
                }
            )
            .execute()
        )

    return {"status": "success", "tier_id": tier_id}


@router.post("/cancel-subscription")
async def cancel_subscription(
    request: CancelSubscriptionRequest,
    current_user: CurrentUser,
    settings=Depends(get_settings),
):
    """Cancel the user's subscription and downgrade to free."""
    from supabase._async.client import create_client

    supabase = await create_client(
        settings.supabase_url,
        settings.supabase_service_key.get_secret_value(),
    )

    # Fetch current profile
    profile_resp = (
        await supabase.table("profiles")
        .select("subscription_tier, paystack_subscription_code, subscription_status")
        .eq("id", str(current_user.id))
        .execute()
    )

    if not profile_resp.data:
        raise HTTPException(status_code=404, detail="Profile not found")

    profile_rows = cast("list[dict[str, Any]]", profile_resp.data)
    profile = profile_rows[0]

    if profile.get("subscription_tier") == "free":
        raise HTTPException(status_code=400, detail="Already on the free tier")

    # If there's a Paystack subscription, cancel it
    subscription_code = profile.get("paystack_subscription_code")
    if subscription_code:
        secret_key = settings.paystack_secret_key.get_secret_value()
        if secret_key:
            client = PaystackClient(secret_key)
            try:
                await client.cancel_subscription(subscription_code, current_user.email or "")
            except PaystackError:
                logger.warning(
                    "Failed to cancel Paystack subscription %s", subscription_code, exc_info=True
                )

    # Downgrade to free
    await (
        supabase.table("profiles")
        .update(
            {
                "subscription_tier": "free",
                "subscription_status": "cancelled",
                "paystack_subscription_code": None,
            }
        )
        .eq("id", str(current_user.id))
        .execute()
    )

    # Record cancellation event
    await (
        supabase.table("payment_events")
        .insert(
            {
                "user_id": str(current_user.id),
                "event_type": "subscription.cancelled",
                "metadata": {
                    "reason": request.reason,
                    "message": request.message,
                    "previous_tier": profile.get("subscription_tier"),
                },
            }
        )
        .execute()
    )

    return {"status": "cancelled", "tier_id": "free"}


@router.post("/webhook")
async def paystack_webhook(
    request: Request,
    settings=Depends(get_settings),
):
    """Handle Paystack webhook events. Verifies HMAC SHA512 signature."""
    from supabase._async.client import create_client

    secret_key = settings.paystack_secret_key.get_secret_value()
    if not secret_key:
        raise HTTPException(status_code=503, detail="Payment service not configured")

    # Verify signature
    signature = request.headers.get("x-paystack-signature", "")
    body = await request.body()
    expected = hmac.new(secret_key.encode(), body, hashlib.sha512).hexdigest()

    if not hmac.compare_digest(signature, expected):
        raise HTTPException(status_code=401, detail="Invalid signature")

    import json

    payload = json.loads(body)
    event_type = payload.get("event", "")
    data = payload.get("data", {})

    logger.info("Paystack webhook: event=%s", event_type)

    supabase = await create_client(
        settings.supabase_url,
        settings.supabase_service_key.get_secret_value(),
    )

    metadata = data.get("metadata", {})
    user_id = metadata.get("user_id")

    if event_type == "charge.success" and user_id:
        tier_id = metadata.get("tier_id")
        if tier_id and tier_id in TIER_CONFIG:
            await (
                supabase.table("profiles")
                .update(
                    {
                        "subscription_tier": tier_id,
                        "subscription_status": "active",
                    }
                )
                .eq("id", user_id)
                .execute()
            )

    elif event_type == "subscription.create" and user_id:
        subscription_code = data.get("subscription_code")
        if subscription_code:
            await (
                supabase.table("profiles")
                .update({"paystack_subscription_code": subscription_code})
                .eq("id", user_id)
                .execute()
            )

    elif event_type in ("subscription.not_renew", "subscription.disable") and user_id:
        await (
            supabase.table("profiles")
            .update(
                {
                    "subscription_tier": "free",
                    "subscription_status": "expired",
                    "paystack_subscription_code": None,
                }
            )
            .eq("id", user_id)
            .execute()
        )

    # Record all webhook events
    if user_id:
        await (
            supabase.table("payment_events")
            .insert(
                {
                    "user_id": user_id,
                    "event_type": event_type,
                    "paystack_reference": data.get("reference"),
                    "amount_kobo": data.get("amount"),
                    "metadata": metadata,
                }
            )
            .execute()
        )

    return {"status": "ok"}


@router.post("/dev-switch-tier")
async def dev_switch_tier(
    request: DevSwitchTierRequest,
    current_user: CurrentUser,
    settings=Depends(get_settings),
):
    """DEV ONLY: Instantly switch tier without payment. Disabled in production."""
    if settings.environment != "development":
        raise HTTPException(status_code=404, detail="Not found")

    if request.tier_id not in TIER_CONFIG:
        raise HTTPException(status_code=400, detail="Invalid tier")

    from supabase._async.client import create_client

    supabase = await create_client(
        settings.supabase_url,
        settings.supabase_service_key.get_secret_value(),
    )

    status = "active" if request.tier_id != "free" else "none"

    await (
        supabase.table("profiles")
        .update(
            {
                "subscription_tier": request.tier_id,
                "subscription_status": status,
            }
        )
        .eq("id", str(current_user.id))
        .execute()
    )

    logger.info("DEV: User %s switched to tier %s", current_user.id, request.tier_id)

    return {"status": "success", "tier_id": request.tier_id}
