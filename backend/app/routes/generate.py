"""Title generation routes."""

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.app.db import get_db
from backend.app.models.activity import Activity
from backend.app.models.athlete import Athlete
from backend.app.schemas import GenerateTitleRequest, GenerateTitleResponse
from backend.app.services.inference import get_title_generator
from ml.common.prompt import activity_to_metadata, build_prompt

router = APIRouter(prefix="/activities", tags=["generate"])


@router.post("/{activity_id}/generate-title", response_model=GenerateTitleResponse)
async def generate_title(
    activity_id: int,
    body: GenerateTitleRequest | None = None,
    db: Session = Depends(get_db),
) -> GenerateTitleResponse:
    body = body or GenerateTitleRequest()
    activity = db.query(Activity).filter(Activity.id == activity_id).one_or_none()
    if activity is None:
        raise HTTPException(status_code=404, detail="Activity not found")

    training_activities = (
        db.query(Activity)
        .join(Athlete)
        .filter(Athlete.is_training_account.is_(True))
        .all()
    )

    metadata = activity_to_metadata(activity)
    examples = []
    if training_activities:
        from ml.common.prompt import find_similar_activities

        similar = find_similar_activities(metadata, training_activities, limit=2)
        examples = [(build_prompt(activity_to_metadata(a)), a.name) for a in similar]

    prompt = build_prompt(metadata, examples=examples)
    generator = get_title_generator()
    suggestions = generator.generate(prompt, num_suggestions=body.num_suggestions)

    return GenerateTitleResponse(
        activity_id=activity.id,
        suggestions=suggestions,
        prompt=prompt,
    )
