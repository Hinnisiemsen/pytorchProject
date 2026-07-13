"""Strava OAuth helpers."""

from __future__ import annotations

from datetime import datetime, timedelta
from urllib.parse import urlencode

from sqlalchemy.orm import Session

from backend.app.config import get_settings
from backend.app.models.athlete import Athlete
from backend.app.security import decrypt_token, encrypt_token
from backend.app.services.strava_client import (
    StravaClient,
    exchange_code_for_tokens,
    is_token_expiring,
    refresh_access_token,
    token_expires_at,
)


def build_authorization_url(*, state: str = "default") -> str:
    settings = get_settings()
    params = {
        "client_id": settings.strava_client_id,
        "redirect_uri": settings.strava_redirect_uri,
        "response_type": "code",
        "approval_prompt": "auto",
        "scope": settings.strava_scopes,
        "state": state,
    }
    return f"{settings.strava_auth_url}?{urlencode(params)}"


async def handle_oauth_callback(
    db: Session,
    code: str,
    *,
    mark_training_account: bool = False,
) -> Athlete:
    token_data = await exchange_code_for_tokens(code)
    access_token = token_data["access_token"]
    refresh_token = token_data["refresh_token"]
    expires_at = token_expires_at(token_data["expires_at"])

    client = StravaClient(access_token)
    try:
        profile = await client.get_athlete()
    finally:
        await client.close()

    strava_id = profile["id"]
    athlete = db.query(Athlete).filter(Athlete.strava_id == strava_id).one_or_none()

    if athlete is None:
        athlete = Athlete(strava_id=strava_id)
        db.add(athlete)

    athlete.firstname = profile.get("firstname")
    athlete.lastname = profile.get("lastname")
    athlete.access_token_encrypted = encrypt_token(access_token)
    athlete.refresh_token_encrypted = encrypt_token(refresh_token)
    athlete.token_expires_at = expires_at

    settings = get_settings()
    if mark_training_account or (
        settings.training_athlete_strava_id and settings.training_athlete_strava_id == strava_id
    ):
        db.query(Athlete).filter(Athlete.is_training_account.is_(True)).update(
            {"is_training_account": False}
        )
        athlete.is_training_account = True

    db.commit()
    db.refresh(athlete)
    return athlete


async def get_valid_access_token(db: Session, athlete: Athlete) -> str:
    if not is_token_expiring(athlete.token_expires_at):
        return decrypt_token(athlete.access_token_encrypted)

    refresh = decrypt_token(athlete.refresh_token_encrypted)
    token_data = await refresh_access_token(refresh)
    athlete.access_token_encrypted = encrypt_token(token_data["access_token"])
    athlete.refresh_token_encrypted = encrypt_token(token_data["refresh_token"])
    athlete.token_expires_at = token_expires_at(token_data["expires_at"])
    athlete.updated_at = datetime.utcnow()
    db.commit()
    return token_data["access_token"]
