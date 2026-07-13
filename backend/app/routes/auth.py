"""OAuth routes."""

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import RedirectResponse
from sqlalchemy.orm import Session

from backend.app.auth.strava import build_authorization_url, handle_oauth_callback
from backend.app.config import get_settings
from backend.app.db import get_db
from backend.app.schemas import AthleteResponse

router = APIRouter(prefix="/auth", tags=["auth"])


@router.get("/strava")
async def strava_login(
    training: bool = Query(default=False),
) -> RedirectResponse:
    state = "training" if training else "user"
    return RedirectResponse(build_authorization_url(state=state))


@router.get("/strava/callback")
async def strava_callback(
    code: str | None = Query(default=None),
    state: str = Query(default="user"),
    error: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> RedirectResponse:
    settings = get_settings()
    if error:
        return RedirectResponse(f"{settings.frontend_url}/?error={error}")
    if not code:
        raise HTTPException(status_code=400, detail="Missing authorization code")

    athlete = await handle_oauth_callback(
        db,
        code,
        mark_training_account=state == "training",
    )
    return RedirectResponse(
        f"{settings.frontend_url}/?connected=1&athlete_id={athlete.id}"
        f"&training={'1' if athlete.is_training_account else '0'}"
    )


@router.get("/me", response_model=AthleteResponse | None)
async def auth_me(db: Session = Depends(get_db)) -> AthleteResponse | None:
    from backend.app.models.athlete import Athlete

    athlete = db.query(Athlete).order_by(Athlete.updated_at.desc()).first()
    if athlete is None:
        return None
    return AthleteResponse.model_validate(athlete)
