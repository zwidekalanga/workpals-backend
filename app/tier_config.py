TIER_CONFIG: dict[str, dict] = {
    "free": {
        "display_name": "Free",
        "price_cents": 0,
        "analyses_per_month": 2,
        "features": ["CV generation", "Apply Fixes", "CV preview & downloads"],
        "paystack_plan_code": "",
    },
    "lite": {
        "display_name": "Lite",
        "price_cents": 300,
        "analyses_per_month": 10,
        "features": [
            "CV generation",
            "Apply Fixes",
            "CV preview & downloads",
            "Unlimited report history",
        ],
        "paystack_plan_code": "PLN_lite_monthly",
    },
    "pro": {
        "display_name": "Pro",
        "price_cents": 600,
        "analyses_per_month": 30,
        "features": [
            "CV generation",
            "Apply Fixes",
            "CV preview & downloads",
            "Unlimited report history",
        ],
        "recommended": True,
        "paystack_plan_code": "PLN_pro_monthly",
    },
    "enterprise": {
        "display_name": "Enterprise",
        "price_cents": 1100,
        "analyses_per_month": -1,  # unlimited
        "features": [
            "CV generation",
            "Apply Fixes",
            "CV preview & downloads",
            "Unlimited report history",
        ],
        "paystack_plan_code": "PLN_enterprise_monthly",
    },
}
