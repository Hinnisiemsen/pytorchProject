"""Pydantic schemas for API responses."""

from datetime import datetime

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    model_path: str
    model_loaded: bool
    training_activities: int


class AthleteResponse(BaseModel):
    id: int
    strava_id: int
    display_name: str
    is_training_account: bool

    model_config = {"from_attributes": True}


class ActivityResponse(BaseModel):
    id: int
    strava_id: int
    name: str
    sport_type: str | None
    activity_type: str | None
    distance: float | None
    moving_time: int | None
    total_elevation_gain: float | None
    average_speed: float | None
    start_date_local: datetime | None
    trainer: bool
    commute: bool
    region: str | None

    model_config = {"from_attributes": True}


class GenerateTitleRequest(BaseModel):
    num_suggestions: int = Field(default=3, ge=1, le=5)


class GenerateTitleResponse(BaseModel):
    activity_id: int
    suggestions: list[str]
    prompt: str


class UpdateTitleRequest(BaseModel):
    title: str = Field(min_length=1, max_length=80)


class SyncResponse(BaseModel):
    synced: int
    skipped_non_rides: int
    pages: int


class AdminStatusResponse(BaseModel):
    training_account: AthleteResponse | None
    activity_count: int
    ride_count: int
    model_path: str
    model_loaded: bool
    latest_dataset: str | None
