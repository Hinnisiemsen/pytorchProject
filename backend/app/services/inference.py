"""Inference service wrapper for FastAPI."""

from functools import lru_cache

from backend.app.config import get_settings
from ml.infer.generate_title import TitleGenerator


@lru_cache
def get_title_generator() -> TitleGenerator:
    settings = get_settings()
    return TitleGenerator(model_path=settings.model_path)
