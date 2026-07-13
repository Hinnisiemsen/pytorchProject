"""Admin routes for sync and training pipeline."""

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.app.db import get_db
from backend.app.models.activity import Activity
from backend.app.models.athlete import Athlete
from backend.app.schemas import AdminStatusResponse, AthleteResponse, SyncResponse
from backend.app.services.inference import get_title_generator
from backend.app.services.sync import sync_athlete_activities, sync_training_account

router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("/status", response_model=AdminStatusResponse)
async def admin_status(db: Session = Depends(get_db)) -> AdminStatusResponse:
    training = db.query(Athlete).filter(Athlete.is_training_account.is_(True)).one_or_none()
    ride_count = db.query(Activity).count()
    generator = get_title_generator()
    datasets_dir = Path("datasets")
    latest_dataset = None
    if datasets_dir.exists():
        files = sorted(datasets_dir.glob("malte_*.jsonl"), reverse=True)
        if files:
            latest_dataset = str(files[0])

    return AdminStatusResponse(
        training_account=AthleteResponse.model_validate(training) if training else None,
        activity_count=ride_count,
        ride_count=ride_count,
        model_path=generator.model_path,
        model_loaded=generator.is_loaded,
        latest_dataset=latest_dataset,
    )


@router.post("/sync/training", response_model=SyncResponse)
async def sync_training(db: Session = Depends(get_db)) -> SyncResponse:
    try:
        result = await sync_training_account(db)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return SyncResponse(**result)


@router.post("/sync/athlete/{athlete_id}", response_model=SyncResponse)
async def sync_athlete(athlete_id: int, db: Session = Depends(get_db)) -> SyncResponse:
    athlete = db.query(Athlete).filter(Athlete.id == athlete_id).one_or_none()
    if athlete is None:
        raise HTTPException(status_code=404, detail="Athlete not found")
    result = await sync_athlete_activities(db, athlete)
    return SyncResponse(**result)


@router.post("/export-dataset")
async def export_dataset(db: Session = Depends(get_db)) -> dict:
    from ml.data.prepare_dataset import export_from_database

    path = export_from_database(db)
    return {"dataset_path": str(path), "message": "Dataset exported successfully"}


@router.post("/mark-training/{athlete_id}")
async def mark_training_account(athlete_id: int, db: Session = Depends(get_db)) -> AthleteResponse:
    athlete = db.query(Athlete).filter(Athlete.id == athlete_id).one_or_none()
    if athlete is None:
        raise HTTPException(status_code=404, detail="Athlete not found")
    db.query(Athlete).filter(Athlete.is_training_account.is_(True)).update(
        {"is_training_account": False}
    )
    athlete.is_training_account = True
    db.commit()
    db.refresh(athlete)
    return AthleteResponse.model_validate(athlete)
