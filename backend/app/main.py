"""FastAPI application entry point."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.config import get_settings
from backend.app.db import init_db
from backend.app.routes import activities, admin, auth, generate
from backend.app.schemas import HealthResponse
from backend.app.services.inference import get_title_generator


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    get_title_generator().load()
    yield


app = FastAPI(
    title="Strava Title Generator",
    description="Generate Strava ride titles in Malte Dietz style",
    version="0.1.0",
    lifespan=lifespan,
)

settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_url, "http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(activities.router)
app.include_router(generate.router)
app.include_router(admin.router)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    from backend.app.db import SessionLocal
    from backend.app.models.activity import Activity
    from backend.app.models.athlete import Athlete

    generator = get_title_generator()
    db = SessionLocal()
    try:
        training = db.query(Athlete).filter(Athlete.is_training_account.is_(True)).one_or_none()
        count = 0
        if training:
            count = db.query(Activity).filter(Activity.athlete_id == training.id).count()
    finally:
        db.close()

    return HealthResponse(
        status="ok",
        model_path=generator.model_path,
        model_loaded=generator.is_loaded,
        training_activities=count,
    )
