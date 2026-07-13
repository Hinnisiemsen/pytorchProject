"""Application configuration."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    strava_client_id: str = ""
    strava_client_secret: str = ""
    strava_redirect_uri: str = "http://localhost:8000/auth/strava/callback"
    secret_key: str = "dev-secret-change-in-production"
    database_url: str = "postgresql://strava:strava@localhost:5432/strava_titles"
    frontend_url: str = "http://localhost:5173"
    training_athlete_strava_id: int | None = None
    model_path: str = "models/malte-title-v1"

    strava_auth_url: str = "https://www.strava.com/oauth/authorize"
    strava_token_url: str = "https://www.strava.com/oauth/token"
    strava_api_base: str = "https://www.strava.com/api/v3"
    strava_scopes: str = "activity:read_all,activity:write"


@lru_cache
def get_settings() -> Settings:
    return Settings()
