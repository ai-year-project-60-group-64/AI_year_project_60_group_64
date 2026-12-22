from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./mental_health.db"
    jwt_secret: SecretStr = Field(min_length=32)
    jwt_expire_minutes: int = Field(default=30, ge=1, le=1440)
    model_dir: Path = Path("artifacts/bert_mental_health_model")
    model_version: str = "1.0.0"
