import os
from .db import SessionLocal
from . import crud
from final import process_image, process_stream, process_video


def run_detection(
    video_path,
    output_video_path,
    cropped_image_dir,
    source=None,
    sample_every_seconds=2.0,
    plate_only=True,
    output_fps=5,
    target_fps=30,
    dedup=True,
):
    os.makedirs(cropped_image_dir, exist_ok=True)
    db = SessionLocal()

    def on_detection(license_data, crop_path, frame_number):
        is_culprit_flag = crud.is_culprit(
            db,
            license_data.get("area_english"),
            license_data.get("number_english")
        )
        crud.create_detection(
            db,
            license_data,
            is_culprit_flag,
            crop_path,
            frame_number,
            source
        )

    try:
        process_video(
            video_path=video_path,
            output_video_path=output_video_path,
            cropped_image_dir=cropped_image_dir,
            on_detection=on_detection,
            sample_every_seconds=sample_every_seconds,
            plate_only=plate_only,
            output_fps=output_fps,
            target_fps=target_fps,
            dedup=dedup,
        )
    finally:
        db.close()


def run_image_detection(image_path, output_image_path, cropped_image_dir, source=None):
    os.makedirs(cropped_image_dir, exist_ok=True)
    db = SessionLocal()
    detections = []

    def on_detection(license_data, crop_path, frame_number):
        is_culprit_flag = crud.is_culprit(
            db,
            license_data.get("area_english"),
            license_data.get("number_english")
        )
        detection = crud.create_detection(
            db,
            license_data,
            is_culprit_flag,
            crop_path,
            frame_number,
            source
        )
        detections.append(detection)

    try:
        process_image(
            image_path=image_path,
            output_image_path=output_image_path,
            cropped_image_dir=cropped_image_dir,
            on_detection=on_detection
        )
    finally:
        db.close()

    return detections


def run_stream_detection(
    stream_url,
    output_video_path,
    cropped_image_dir,
    source=None,
    max_frames=None
):
    os.makedirs(cropped_image_dir, exist_ok=True)
    db = SessionLocal()

    def on_detection(license_data, crop_path, frame_number):
        is_culprit_flag = crud.is_culprit(
            db,
            license_data.get("area_english"),
            license_data.get("number_english")
        )
        crud.create_detection(
            db,
            license_data,
            is_culprit_flag,
            crop_path,
            frame_number,
            source
        )

    try:
        process_stream(
            stream_url=stream_url,
            output_video_path=output_video_path,
            cropped_image_dir=cropped_image_dir,
            max_frames=max_frames,
            on_detection=on_detection
        )
    finally:
        db.close()
