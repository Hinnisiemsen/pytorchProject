"""Activity sync from Strava to database."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy.orm import Session

from backend.app.models.activity import Activity
from backend.app.models.athlete import Athlete
from backend.app.services.strava_client import StravaClient


def _parse_start_date(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None


def activity_from_strava_payload(payload: dict, athlete_id: int) -> Activity:
    latlng = payload.get("start_latlng") or []
    return Activity(
        strava_id=payload["id"],
        athlete_id=athlete_id,
        name=payload.get("name") or "",
        sport_type=payload.get("sport_type"),
        activity_type=payload.get("type"),
        distance=payload.get("distance"),
        moving_time=payload.get("moving_time"),
        elapsed_time=payload.get("elapsed_time"),
        total_elevation_gain=payload.get("total_elevation_gain"),
        average_speed=payload.get("average_speed"),
        max_speed=payload.get("max_speed"),
        start_date_local=_parse_start_date(payload.get("start_date_local")),
        trainer=bool(payload.get("trainer")),
        commute=bool(payload.get("commute")),
        description=payload.get("description"),
        start_lat=latlng[0] if len(latlng) > 0 else None,
        start_lng=latlng[1] if len(latlng) > 1 else None,
        raw_payload=payload,
        synced_at=datetime.utcnow(),
    )


async def sync_athlete_activities(db: Session, athlete: Athlete, *, rides_only: bool = True) -> dict:
    from backend.app.auth.strava import get_valid_access_token

    access_token = await get_valid_access_token(db, athlete)
    client = StravaClient(access_token)
    synced = 0
    skipped = 0
    page = 1

    try:
        while True:
            activities = await client.list_activities(page=page, per_page=200)
            if not activities:
                break

            for payload in activities:
                if rides_only and not Activity.is_ride(
                    payload.get("sport_type"), payload.get("type")
                ):
                    skipped += 1
                    continue

                existing = (
                    db.query(Activity)
                    .filter(Activity.strava_id == payload["id"])
                    .one_or_none()
                )
                if existing:
                    updated = activity_from_strava_payload(payload, athlete.id)
                    for field in (
                        "name",
                        "sport_type",
                        "activity_type",
                        "distance",
                        "moving_time",
                        "elapsed_time",
                        "total_elevation_gain",
                        "average_speed",
                        "max_speed",
                        "description",
                        "start_date_local",
                        "trainer",
                        "commute",
                        "start_lat",
                        "start_lng",
                    ):
                        setattr(existing, field, getattr(updated, field))
                    existing.raw_payload = payload
                    existing.synced_at = datetime.utcnow()
                else:
                    db.add(activity_from_strava_payload(payload, athlete.id))
                synced += 1

            db.commit()
            if len(activities) < 200:
                break
            page += 1
    finally:
        await client.close()

    return {"synced": synced, "skipped_non_rides": skipped, "pages": page}


async def sync_training_account(db: Session) -> dict:
    athlete = db.query(Athlete).filter(Athlete.is_training_account.is_(True)).one_or_none()
    if not athlete:
        raise ValueError("No training account configured. Connect Strava and mark as training account.")
    return await sync_athlete_activities(db, athlete, rides_only=True)
