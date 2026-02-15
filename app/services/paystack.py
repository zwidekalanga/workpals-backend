"""Paystack API client for payment processing."""

import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class PaystackError(Exception):
    """Raised when a Paystack API call fails."""

    def __init__(self, message: str, status_code: int | None = None):
        self.status_code = status_code
        super().__init__(message)


class PaystackClient:
    BASE_URL = "https://api.paystack.co"

    def __init__(self, secret_key: str):
        self._secret_key = secret_key

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._secret_key}",
            "Content-Type": "application/json",
        }

    async def initialize_transaction(
        self,
        email: str,
        amount_kobo: int,
        plan_code: str | None = None,
        metadata: dict[str, Any] | None = None,
        callback_url: str | None = None,
    ) -> dict[str, Any]:
        """Initialize a Paystack transaction. Returns authorization_url and reference."""
        payload: dict[str, Any] = {
            "email": email,
            "amount": amount_kobo,
        }
        if plan_code:
            payload["plan"] = plan_code
        if metadata:
            payload["metadata"] = metadata
        if callback_url:
            payload["callback_url"] = callback_url

        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{self.BASE_URL}/transaction/initialize",
                headers=self._headers(),
                json=payload,
            )

        if resp.status_code != 200:
            raise PaystackError(f"Initialize failed: {resp.text}", resp.status_code)

        data = resp.json()
        if not data.get("status"):
            raise PaystackError(data.get("message", "Unknown error"))

        return data["data"]

    async def verify_transaction(self, reference: str) -> dict[str, Any]:
        """Verify a Paystack transaction by reference."""
        async with httpx.AsyncClient() as client:
            resp = await client.get(
                f"{self.BASE_URL}/transaction/verify/{reference}",
                headers=self._headers(),
            )

        if resp.status_code != 200:
            raise PaystackError(f"Verify failed: {resp.text}", resp.status_code)

        data = resp.json()
        if not data.get("status"):
            raise PaystackError(data.get("message", "Unknown error"))

        return data["data"]

    async def cancel_subscription(self, subscription_code: str, email_token: str) -> dict[str, Any]:
        """Disable/cancel a Paystack subscription."""
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{self.BASE_URL}/subscription/disable",
                headers=self._headers(),
                json={
                    "code": subscription_code,
                    "token": email_token,
                },
            )

        if resp.status_code != 200:
            raise PaystackError(f"Cancel failed: {resp.text}", resp.status_code)

        data = resp.json()
        if not data.get("status"):
            raise PaystackError(data.get("message", "Unknown error"))

        return data["data"]
