import os
import time
import shutil
import threading
from uuid import uuid4
from urllib.parse import urlparse
import requests
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session
from .db import SessionLocal, init_db
from .models import Base, Culprit
from . import crud, schemas
from .detector import run_detection, run_image_detection, run_stream_detection

app = FastAPI()
os.makedirs("output", exist_ok=True)
app.mount("/static", StaticFiles(directory="output"), name="static")

JOBS = {}


def static_url(output_path: str) -> str:
    """Map a path under ./output to its /static URL."""
    rel_path = os.path.relpath(output_path, "output")
    return f"/static/{rel_path.replace(os.sep, '/')}"


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def download_url_to_file(url: str, dest_path: str, timeout: int = 30):
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise HTTPException(status_code=400, detail="Only http/https URLs are supported.")

    with requests.get(url, stream=True, timeout=timeout) as response:
        if response.status_code != 200:
            raise HTTPException(status_code=400, detail="Failed to download URL content.")
        with open(dest_path, "wb") as out_file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    out_file.write(chunk)


@app.on_event("startup")
def on_startup():
    # Postgres in docker-compose may not be ready when the app starts, so retry.
    last_error = None
    for _ in range(10):
        try:
            init_db(Base)
            return
        except OperationalError as exc:
            last_error = exc
            time.sleep(2)
    raise RuntimeError(f"Database not reachable on startup: {last_error}")


@app.post("/detect/video", response_model=schemas.JobStatus)
def detect_video(
    video_path: str | None = None,
    file: UploadFile | None = File(default=None)
):
    if not video_path and not file:
        raise HTTPException(status_code=400, detail="Provide video_path or upload a file.")

    if file:
        uploads_dir = "uploads"
        os.makedirs(uploads_dir, exist_ok=True)
        upload_name = f"{uuid4().hex}_{file.filename}"
        video_path = os.path.join(uploads_dir, upload_name)
        with open(video_path, "wb") as out_file:
            shutil.copyfileobj(file.file, out_file)

    job_id = uuid4().hex
    output_video_path = os.path.join("output", "video", f"{job_id}.mp4")
    output_video_url = static_url(output_video_path)
    cropped_image_dir = os.path.join("output", "image", job_id)

    JOBS[job_id] = {
        "status": "running",
        "output_video_path": output_video_path,
        "output_video_url": output_video_url,
        "error": None
    }

    def job_runner():
        try:
            run_detection(
                video_path=video_path,
                output_video_path=output_video_path,
                cropped_image_dir=cropped_image_dir,
                source=video_path
            )
            JOBS[job_id]["status"] = "completed"
        except Exception as exc:
            JOBS[job_id]["status"] = "failed"
            JOBS[job_id]["error"] = str(exc)

    threading.Thread(target=job_runner, daemon=True).start()

    return schemas.JobStatus(
        job_id=job_id, status="running",
        output_video_path=output_video_path, output_video_url=output_video_url
    )


@app.post("/detect/image", response_model=schemas.ImageDetectionResponse)
def detect_image(
    image_path: str | None = None,
    file: UploadFile | None = File(default=None)
):
    if not image_path and not file:
        raise HTTPException(status_code=400, detail="Provide image_path or upload a file.")

    if file:
        uploads_dir = "uploads"
        os.makedirs(uploads_dir, exist_ok=True)
        upload_name = f"{uuid4().hex}_{file.filename}"
        image_path = os.path.join(uploads_dir, upload_name)
        with open(image_path, "wb") as out_file:
            shutil.copyfileobj(file.file, out_file)

    output_image_path = os.path.join("output", "image", f"{uuid4().hex}.jpg")
    cropped_image_dir = os.path.join("output", "image", "crops", uuid4().hex)

    try:
        detections = run_image_detection(
            image_path=image_path,
            output_image_path=output_image_path,
            cropped_image_dir=cropped_image_dir,
            source=image_path
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Detection failed: {exc}")

    return schemas.ImageDetectionResponse(
        detections=detections,
        output_image_path=output_image_path,
        output_image_url=static_url(output_image_path)
    )


@app.post("/detect/image-url", response_model=schemas.ImageDetectionResponse)
def detect_image_url(url: str):
    uploads_dir = "uploads"
    os.makedirs(uploads_dir, exist_ok=True)
    image_path = os.path.join(uploads_dir, f"{uuid4().hex}.img")
    download_url_to_file(url, image_path)

    output_image_path = os.path.join("output", "image", f"{uuid4().hex}.jpg")
    cropped_image_dir = os.path.join("output", "image", "crops", uuid4().hex)

    try:
        detections = run_image_detection(
            image_path=image_path,
            output_image_path=output_image_path,
            cropped_image_dir=cropped_image_dir,
            source=url
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Detection failed: {exc}")

    return schemas.ImageDetectionResponse(
        detections=detections,
        output_image_path=output_image_path,
        output_image_url=static_url(output_image_path)
    )


@app.post("/detect/live", response_model=schemas.JobStatus)
def detect_live(
    stream_url: str,
    max_frames: int | None = 300
):
    job_id = uuid4().hex
    output_video_path = os.path.join("output", "video", f"{job_id}.mp4")
    output_video_url = static_url(output_video_path)
    cropped_image_dir = os.path.join("output", "image", job_id)

    JOBS[job_id] = {
        "status": "running",
        "output_video_path": output_video_path,
        "output_video_url": output_video_url,
        "error": None
    }

    def job_runner():
        try:
            run_stream_detection(
                stream_url=stream_url,
                output_video_path=output_video_path,
                cropped_image_dir=cropped_image_dir,
                source=stream_url,
                max_frames=max_frames
            )
            JOBS[job_id]["status"] = "completed"
        except Exception as exc:
            JOBS[job_id]["status"] = "failed"
            JOBS[job_id]["error"] = str(exc)

    threading.Thread(target=job_runner, daemon=True).start()

    return schemas.JobStatus(
        job_id=job_id, status="running",
        output_video_path=output_video_path, output_video_url=output_video_url
    )


@app.post("/detect/video-url", response_model=schemas.JobStatus)
def detect_video_url(url: str):
    uploads_dir = "uploads"
    os.makedirs(uploads_dir, exist_ok=True)
    video_path = os.path.join(uploads_dir, f"{uuid4().hex}.mp4")
    download_url_to_file(url, video_path)

    job_id = uuid4().hex
    output_video_path = os.path.join("output", "video", f"{job_id}.mp4")
    output_video_url = static_url(output_video_path)
    cropped_image_dir = os.path.join("output", "image", job_id)

    JOBS[job_id] = {
        "status": "running",
        "output_video_path": output_video_path,
        "output_video_url": output_video_url,
        "error": None
    }

    def job_runner():
        try:
            run_detection(
                video_path=video_path,
                output_video_path=output_video_path,
                cropped_image_dir=cropped_image_dir,
                source=url
            )
            JOBS[job_id]["status"] = "completed"
        except Exception as exc:
            JOBS[job_id]["status"] = "failed"
            JOBS[job_id]["error"] = str(exc)

    threading.Thread(target=job_runner, daemon=True).start()

    return schemas.JobStatus(
        job_id=job_id, status="running",
        output_video_path=output_video_path, output_video_url=output_video_url
    )


@app.get("/jobs/{job_id}", response_model=schemas.JobStatus)
def get_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return schemas.JobStatus(job_id=job_id, **job)


@app.get("/detections", response_model=list[schemas.DetectionOut])
def list_detections(limit: int = 50, db: Session = Depends(get_db)):
    return crud.list_detections(db, limit=limit)


@app.get("/culprits", response_model=list[schemas.CulpritOut])
def list_culprits(db: Session = Depends(get_db)):
    return db.query(Culprit).order_by(Culprit.id.desc()).all()


@app.post("/culprits", response_model=schemas.CulpritOut)
def add_culprit(payload: schemas.CulpritCreate, db: Session = Depends(get_db)):
    return crud.create_culprit(db, payload.area_english, payload.number_english, payload.charges)


@app.post("/culprits/load")
def load_culprits(json_path: str = "culprit.json", db: Session = Depends(get_db)):
    if not os.path.exists(json_path):
        raise HTTPException(status_code=404, detail="JSON file not found.")
    created = crud.load_culprits_from_json(db, json_path)
    return {"created": created}
