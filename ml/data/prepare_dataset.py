"""Dataset preparation from database or sample data."""

from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path

from sqlalchemy.orm import Session

from ml.common.prompt import activity_to_metadata, build_prompt, is_generic_title

DATASETS_DIR = Path("datasets")
SAMPLE_DATASET = Path("datasets/sample_malte_rides.jsonl")


def export_from_database(db: Session, output_name: str | None = None) -> Path:
    from backend.app.models.activity import Activity
    from backend.app.models.athlete import Athlete

    athlete = db.query(Athlete).filter(Athlete.is_training_account.is_(True)).one_or_none()
    if athlete is None:
        raise ValueError("No training account found")

    activities = (
        db.query(Activity)
        .filter(Activity.athlete_id == athlete.id)
        .order_by(Activity.start_date_local.asc().nullsfirst())
        .all()
    )
    return export_activities(activities, output_name=output_name)


def export_activities(activities: list, output_name: str | None = None) -> Path:
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    name = output_name or f"malte_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.jsonl"
    output_path = DATASETS_DIR / name

    records = []
    for activity in activities:
        title = (getattr(activity, "name", "") or "").strip()
        if is_generic_title(title):
            continue
        metadata = activity_to_metadata(activity)
        records.append(
            {
                "input": build_prompt(metadata),
                "target": title,
                "start_date_local": (
                    activity.start_date_local.isoformat()
                    if getattr(activity, "start_date_local", None)
                    else None
                ),
            }
        )

    records.sort(key=lambda r: r.get("start_date_local") or "")
    splits = split_temporal(records)

    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps({"input": record["input"], "target": record["target"]}, ensure_ascii=False))
            f.write("\n")

    for split_name, split_records in splits.items():
        split_path = output_path.with_name(output_path.stem + f"_{split_name}.jsonl")
        with split_path.open("w", encoding="utf-8") as f:
            for record in split_records:
                f.write(
                    json.dumps({"input": record["input"], "target": record["target"]}, ensure_ascii=False)
                )
                f.write("\n")

    return output_path


def split_temporal(records: list[dict], train_ratio: float = 0.8, val_ratio: float = 0.1) -> dict[str, list[dict]]:
    if not records:
        return {"train": [], "val": [], "test": []}
    n = len(records)
    train_end = max(1, int(n * train_ratio))
    val_end = max(train_end + 1, int(n * (train_ratio + val_ratio))) if n > 2 else train_end
    return {
        "train": records[:train_end],
        "val": records[train_end:val_end],
        "test": records[val_end:],
    }


def create_sample_dataset() -> Path:
    """Create a sample dataset mimicking Malte-style German ride titles."""
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    samples = [
        ("87.3", "842", "192", "Sonntag", "Abend", "GravelRide", "27.2", "Münsterland", "Sonntagsgravel mit Sidequest Kaffee"),
        ("62.0", "420", "145", "Samstag", "Vormittag", "Ride", "25.7", "Emsland", "Samstagsrunde durchs Emsland"),
        ("45.5", "310", "98", "Mittwoch", "Abend", "Ride", "27.8", None, "Feierabendrunde mit Tailwind"),
        ("120.0", "980", "280", "Samstag", "Vormittag", "GravelRide", "25.7", "Münsterland", "Gravelmarathon im Münsterland"),
        ("35.2", "180", "75", "Dienstag", "Abend", "Ride", "28.1", None, "Kurze Runde, lange Freude"),
        ("78.0", "650", "175", "Sonntag", "Nachmittag", "MountainBikeRide", "26.7", "Teutoburger Wald", "MTB im Teutoburger Wald"),
        ("52.0", "290", "120", "Donnerstag", "Abend", "Ride", "26.0", None, "Donnerstagsrunde gegen den Wind"),
        ("95.0", "720", "210", "Sonntag", "Vormittag", "GravelRide", "27.1", "Münsterland", "Gravel und Kaffee, perfekte Kombi"),
        ("28.0", "120", "55", "Montag", "Abend", "Ride", "30.5", None, "Montagsreset auf dem Rad"),
        ("68.0", "540", "160", "Freitag", "Abend", "Ride", "25.5", "Münster", "Feierabend-Gravel aus Münster"),
        ("110.0", "890", "260", "Samstag", "Vormittag", "Ride", "25.4", "Emsland", "Lange Samstagsrunde, kurze Pause"),
        ("41.0", "220", "88", "Mittwoch", "Vormittag", "Ride", "28.0", None, "Mittwochmorgen mit Sonne"),
        ("55.0", "380", "125", "Donnerstag", "Abend", "GravelRide", "26.4", "Münsterland", "Gravel after work"),
        ("72.0", "610", "168", "Sonntag", "Abend", "Ride", "25.7", "Emsland", "Sonntagsausfahrt mit Gruppenvibes"),
        ("33.0", "150", "62", "Dienstag", "Abend", "Ride", "31.9", None, "Kurz und knackig"),
        ("88.0", "760", "195", "Samstag", "Nachmittag", "GravelRide", "27.1", "Münsterland", "Gravel-Sampler im Münsterland"),
        ("48.0", "260", "105", "Freitag", "Abend", "Ride", "27.4", None, "Freitag, Rad, Glück"),
        ("102.0", "810", "240", "Sonntag", "Vormittag", "Ride", "25.5", "Emsland", "Century-Versuch im Emsland"),
        ("39.0", "200", "82", "Montag", "Abend", "Ride", "28.5", None, "Montagabend gegen die Müdigkeit"),
        ("64.0", "480", "138", "Samstag", "Abend", "MountainBikeRide", "27.8", "Teutoburger Wald", "MTB-Session im Wald"),
    ]

    records = []
    for dist, hm, dur, weekday, tod, sport, speed, region, title in samples:
        region_part = f", Region: {region}" if region else ""
        prompt = (
            f"Ride: Distanz {dist} km, {hm} hm, {dur}m, {weekday} {tod}, {sport}, "
            f"Tempo {speed} km/h{region_part}\nTitel:"
        )
        records.append({"input": prompt, "target": title})

    random.shuffle(records)
    with SAMPLE_DATASET.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    splits = split_temporal(records)
    for split_name, split_records in splits.items():
        split_path = SAMPLE_DATASET.with_name(SAMPLE_DATASET.stem + f"_{split_name}.jsonl")
        with split_path.open("w", encoding="utf-8") as f:
            for record in split_records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return SAMPLE_DATASET


if __name__ == "__main__":
    path = create_sample_dataset()
    print(f"Sample dataset written to {path}")
