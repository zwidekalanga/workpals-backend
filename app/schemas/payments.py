from pydantic import BaseModel


class InitPaymentRequest(BaseModel):
    tier_id: str


class CancelSubscriptionRequest(BaseModel):
    reason: str | None = None
    message: str | None = None


class DevSwitchTierRequest(BaseModel):
    tier_id: str
