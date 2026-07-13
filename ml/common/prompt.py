"""Shared prompt building utilities for training and inference."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

DEFAULT_TITLES = {
    "",
    "morning ride",
    "lunch ride",
    "afternoon ride",
    "evening ride",
    "night ride",
    "morning run",
    "afternoon run",
    "evening run",
}

WEEKDAYS_DE = [
    "Montag",
    "Dienstag",
    "Mittwoch",
    "Donnerstag",
    "Freitag",
    "Samstag",
    "Sonntag",
]

TIME_BUCKETS = [
    (5, "Früh morgens"),
    (10, "Vormittag"),
    (14, "Mittag"),
    (18, "Nachmittag"),
    (22, "Abend"),
    (24, "Nacht"),
]


@dataclass
class RideMetadata:
    distance_km: float | None
    elevation_m: float | None
    duration_min: int | None
    weekday: str | None
    time_of_day: str | None
    sport_type: str | None
    avg_speed_kmh: float | None
    region: str | None
    trainer: bool
    commute: bool


def format_duration(seconds: int | None) -> str | None:
    if not seconds:
        return None
    hours, rem = divmod(seconds, 3600)
    minutes = rem // 60
    if hours:
        return f"{hours}h {minutes}m"
    return f"{minutes}m"


def time_bucket(hour: int) -> str:
    for limit, label in TIME_BUCKETS:
        if hour < limit:
            return label
    return "Nacht"


def activity_to_metadata(activity: Any) -> RideMetadata:
    start: datetime | None = getattr(activity, "start_date_local", None)
    weekday = WEEKDAYS_DE[start.weekday()] if start else None
    tod = time_bucket(start.hour) if start else None
    avg_speed = getattr(activity, "average_speed", None)
    return RideMetadata(
        distance_km=round(activity.distance / 1000, 1) if getattr(activity, "distance", None) else None,
        elevation_m=round(activity.total_elevation_gain)
        if getattr(activity, "total_elevation_gain", None)
        else None,
        duration_min=(activity.moving_time // 60) if getattr(activity, "moving_time", None) else None,
        weekday=weekday,
        time_of_day=tod,
        sport_type=getattr(activity, "sport_type", None) or getattr(activity, "activity_type", None),
        avg_speed_kmh=round(avg_speed * 3.6, 1) if avg_speed else None,
        region=getattr(activity, "region", None),
        trainer=bool(getattr(activity, "trainer", False)),
        commute=bool(getattr(activity, "commute", False)),
    )


def metadata_from_dict(data: dict[str, Any]) -> RideMetadata:
    return RideMetadata(
        distance_km=data.get("distance_km"),
        elevation_m=data.get("elevation_m"),
        duration_min=data.get("duration_min"),
        weekday=data.get("weekday"),
        time_of_day=data.get("time_of_day"),
        sport_type=data.get("sport_type"),
        avg_speed_kmh=data.get("avg_speed_kmh"),
        region=data.get("region"),
        trainer=bool(data.get("trainer", False)),
        commute=bool(data.get("commute", False)),
    )


def build_prompt(metadata: RideMetadata, examples: list[tuple[str, str]] | None = None) -> str:
    parts: list[str] = []
    if examples:
        for example_input, example_title in examples:
            parts.append(f"{example_input} {example_title}")

    ride_parts: list[str] = []
    if metadata.distance_km is not None:
        ride_parts.append(f"Distanz {metadata.distance_km} km")
    if metadata.elevation_m is not None:
        ride_parts.append(f"{metadata.elevation_m} hm")
    if metadata.duration_min is not None:
        ride_parts.append(format_duration(metadata.duration_min * 60) or "")
    if metadata.weekday:
        ride_parts.append(metadata.weekday)
    if metadata.time_of_day:
        ride_parts.append(metadata.time_of_day)
    if metadata.sport_type:
        ride_parts.append(metadata.sport_type)
    if metadata.avg_speed_kmh is not None:
        ride_parts.append(f"Tempo {metadata.avg_speed_kmh} km/h")
    if metadata.region:
        ride_parts.append(f"Region: {metadata.region}")
    if metadata.trainer:
        ride_parts.append("Trainer")
    if metadata.commute:
        ride_parts.append("Pendeln")

    ride_line = "Ride: " + ", ".join(p for p in ride_parts if p)
    parts.append(f"{ride_line}\nTitel:")
    return "\n".join(parts)


def is_generic_title(title: str | None) -> bool:
    if not title:
        return True
    normalized = title.strip().lower()
    return normalized in DEFAULT_TITLES or normalized.startswith("morning ") or normalized.startswith("afternoon ")


def find_similar_activities(metadata: RideMetadata, activities: list[Any], limit: int = 3) -> list[Any]:
    def score(activity: Any) -> float:
        meta = activity_to_metadata(activity)
        distance_diff = abs((meta.distance_km or 0) - (metadata.distance_km or 0))
        elevation_diff = abs((meta.elevation_m or 0) - (metadata.elevation_m or 0))
        sport_match = 0 if meta.sport_type == metadata.sport_type else 5
        return distance_diff + elevation_diff * 0.01 + sport_match

    candidates = [a for a in activities if not is_generic_title(getattr(a, "name", ""))]
    return sorted(candidates, key=score)[:limit]
