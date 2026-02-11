from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "workpals-api"
    environment: str = "development"
    debug: bool = False
    supabase_url: str = "http://localhost:54321"
    supabase_service_key: SecretStr = SecretStr("")
    supabase_db_url: str = "postgresql://postgres:postgres@localhost:54322/postgres"
    redis_url: str = "redis://localhost:6379"
    openrouter_api_key: SecretStr = SecretStr("")
    allowed_origins: list[str] = ["http://localhost:3000"]
