from datetime import datetime
from typing import Optional
from pydantic import BaseModel, ConfigDict


class CulpritCreate(BaseModel):
    area_english: str
    number_english: str
    charges: Optional[str] = None


class CulpritOut(CulpritCreate):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime


class DetectionOut(BaseModel):
    id: int
    timestamp: datetime
    area_bangla: Optional[str] = None
    area_english: Optional[str] = None
    number_bangla: Optional[str] = None
    number_english: Optional[str] = None
    original_text: Optional[str] = None
    speed: Optional[float] = None
    is_culprit: bool
    crop_path: Optional[str] = None
    frame_number: Optional[int] = None
    source: Optional[str] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class JobStatus(BaseModel):
    job_id: str
    status: str
    output_video_path: Optional[str] = None
    output_video_url: Optional[str] = None
    error: Optional[str] = None


class ImageDetectionResponse(BaseModel):
    detections: list[DetectionOut]
    output_image_path: Optional[str] = None
    output_image_url: Optional[str] = None
