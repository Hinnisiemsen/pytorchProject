"""Activity routes."""

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.app.auth.strava import get_valid_access_token
from backend.app.db import get_db
from backend.app.models.activity import Activity
from backend.app.models.athlete import Athlete
from backend.app.schemas import ActivityResponse, AthleteResponse, UpdateTitleRequest
from backend.app.services.strava_client import StravaClient

router = APIRouter(prefix="/activities", tags=["activities"])


def _get_current_athlete(db: Session, athlete_id: int | None = Query(default=None)) -> Athlete:
    query = db.query(Athlete)
    if athlete_id is not None:
        athlete = query.filter(Athlete.id == athlete_id).one_or_none()
    else:
        athlete = query.order_by(Athlete.updated_at.desc()).first()
    if athlete is None:
        raise HTTPException(status_code=401, detail="No connected Strava account")
    return athlete


@router.get("", response_model=list[ActivityResponse])
async def list_activities(
    db: Session = Depends(get_db),
    athlete_id: int | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
) -> list[Activity]:
    athlete = _get_current_athlete(db, athlete_id)
    return (
        db.query(Activity)
        .filter(Activity.athlete_id == athlete.id)
        .order_by(Activity.start_date_local.desc().nullslast())
        .limit(limit)
        .all()
    )


@router.get("/training", response_model=list[ActivityResponse])
async def list_training_activities(
    db: Session = Depends(get_db),
    limit: int = Query(default=200, ge=1, le=500),
) -> list[Activity]:
    athlete = db.query(Athlete).filter(Athlete.is_training_account.is_(True)).one_or_none()
    if athlete is None:
        raise HTTPException(status_code=404, detail="Training account not configured")
    return (
        db.query(Activity)
        .filter(Activity.athlete_id == athlete.id)
        .order_by(Activity.start_date_local.desc().nullslast())
        .limit(limit)
        .all()
    )


@router.get("/me", response_model=AthleteResponse)
async def get_current_athlete_info(
    db: Session = Depends(get_db),
    athlete_id: int | None = Query(default=None),
) -> Athlete:
    return _get_current_athlete(db, athlete_id)


@router.put("/{activity_id}/title", response_model=ActivityResponse)
async def update_activity_title(
    activity_id: int,
    body: UpdateTitleRequest,
    db: Session = Depends(get_db),
    athlete_id: int | None = Query(default=None),
) -> Activity:
    athlete = _get_current_athlete(db, athlete_id)
    activity = (
        db.query(Activity)
        .filter(Activity.id == activity_id, Activity.athlete_id == athlete.id)
        .one_or_none()
    )
    if activity is None:
        raise HTTPException(status_code=404, detail="Activity not found")

    access_token = await get_valid_access_token(db, athlete)
    client = StravaClient(access_token)
    try:
        await client.update_activity_name(activity.strava_id, body.title)
    finally:
        await client.close()

    activity.name = body.title
    db.commit()
    db.refresh(activity)
    return activity
