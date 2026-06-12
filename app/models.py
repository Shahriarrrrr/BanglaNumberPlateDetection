from datetime import datetime
from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class Culprit(Base):
    __tablename__ = "culprits"

    id = Column(Integer, primary_key=True, index=True)
    area_english = Column(String(64), nullable=False)
    number_english = Column(String(16), nullable=False)
    charges = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    __table_args__ = (
        UniqueConstraint("area_english", "number_english", name="uq_culprit_plate"),
    )


class Detection(Base):
    __tablename__ = "detections"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, nullable=False)
    area_bangla = Column(String(128), nullable=True)
    area_english = Column(String(64), nullable=True)
    number_bangla = Column(String(32), nullable=True)
    number_english = Column(String(16), nullable=True)
    original_text = Column(Text, nullable=True)
    speed = Column(Float, nullable=True)
    is_culprit = Column(Boolean, default=False, nullable=False)
    crop_path = Column(String(255), nullable=True)
    frame_number = Column(Integer, nullable=True)
    source = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
