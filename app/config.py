import json
from urllib.parse import urlparse

from arq.connections import RedisSettings
from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "workpals-backend"
    environment: str = "development"
    debug: bool = False
    supabase_url: str = "http://localhost:54321"
    supabase_service_key: SecretStr = SecretStr("")
    supabase_db_url: str = "postgresql://postgres:postgres@localhost:54322/postgres"
    redis_url: str = "redis://localhost:6379"
    openrouter_api_key: SecretStr = SecretStr("")
    allowed_origins: str = "http://localhost:3000"
    paystack_secret_key: SecretStr = SecretStr("")
    paystack_public_key: str = ""

    @field_validator("allowed_origins", mode="before")
    @classmethod
    def _parse_origins(cls, v: object) -> object:
        if isinstance(v, list):
            return ",".join(v)
        return v

    @property
    def allowed_origins_list(self) -> list[str]:
        """Parse allowed_origins as comma-separated or JSON array."""
        raw = self.allowed_origins.strip()
        if raw.startswith("["):
            return json.loads(raw)
        return [s.strip() for s in raw.split(",") if s.strip()]

    @property
    def arq_redis_settings(self) -> RedisSettings:
        parsed = urlparse(self.redis_url)
        return RedisSettings(
            host=parsed.hostname or "localhost",
            port=parsed.port or 6379,
            database=int(parsed.path.lstrip("/") or 0),
            password=parsed.password,
        )
