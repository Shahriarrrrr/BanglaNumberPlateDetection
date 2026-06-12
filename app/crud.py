import json
from datetime import datetime
from sqlalchemy.orm import Session
from .models import Culprit, Detection


def create_culprit(db: Session, area_english: str, number_english: str, charges: str | None = None):
    existing = (
        db.query(Culprit)
        .filter(Culprit.area_english == area_english, Culprit.number_english == number_english)
        .first()
    )
    if existing:
        return existing

    culprit = Culprit(area_english=area_english, number_english=number_english, charges=charges)
    db.add(culprit)
    db.commit()
    db.refresh(culprit)
    return culprit


def is_culprit(db: Session, area_english: str, number_english: str) -> bool:
    return (
        db.query(Culprit)
        .filter(Culprit.area_english == area_english, Culprit.number_english == number_english)
        .first()
        is not None
    )


def create_detection(
    db: Session,
    license_data: dict,
    is_culprit_flag: bool,
    crop_path: str | None,
    frame_number: int | None,
    source: str | None
):
    timestamp = datetime.fromisoformat(license_data["timestamp"])
    detection = Detection(
        timestamp=timestamp,
        area_bangla=license_data.get("area_bangla"),
        area_english=license_data.get("area_english"),
        number_bangla=license_data.get("number_bangla"),
        number_english=license_data.get("number_english"),
        original_text=license_data.get("original_text"),
        speed=license_data.get("speed"),
        is_culprit=is_culprit_flag,
        crop_path=crop_path,
        frame_number=frame_number,
        source=source
    )
    db.add(detection)
    db.commit()
    db.refresh(detection)
    return detection


def list_detections(db: Session, limit: int = 50):
    return db.query(Detection).order_by(Detection.id.desc()).limit(limit).all()


def load_culprits_from_json(db: Session, json_path: str):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        data = [data]

    created = 0
    for item in data:
        area_english = item.get("area_english")
        number_english = item.get("number_english")
        charges = item.get("charges") or item.get("Charges")

        if not area_english or not number_english:
            continue

        if not is_culprit(db, area_english, number_english):
            create_culprit(db, area_english, number_english, charges)
            created += 1

    return created
