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


def _looks_like_direct_video(url: str) -> bool:
    path = urlparse(url).path.lower()
    return path.endswith((".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"))


def download_video_url(url: str, dest_path: str, max_height: int = 720):
    """Download a video from a direct media URL or a hosting site (YouTube, etc.).

    Direct media files are streamed straight to disk. Everything else is handed
    to yt-dlp, which resolves the real stream for YouTube and similar sites
    (a plain requests.get would just fetch the HTML watch page).

    max_height caps the resolution. YouTube serves <=720p as a single progressive
    mp4 (no merge needed); 1080p+ comes as separate video/audio streams that
    yt-dlp must merge with ffmpeg, so that path requires ffmpeg on PATH.
    """
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise HTTPException(status_code=400, detail="Only http/https URLs are supported.")

    if _looks_like_direct_video(url):
        download_url_to_file(url, dest_path)
        return

    has_ffmpeg = shutil.which("ffmpeg") is not None
    if max_height > 720 and not has_ffmpeg:
        raise HTTPException(
            status_code=503,
            detail=(
                f"max_height={max_height} needs ffmpeg on PATH to merge the separate "
                "video/audio streams YouTube serves above 720p. Install ffmpeg, or use "
                "max_height<=720."
            ),
        )

    try:
        import yt_dlp
    except ImportError:
        raise HTTPException(
            status_code=500,
            detail="yt-dlp is required for YouTube/streaming URLs. Install it: pip install yt-dlp",
        )

    if has_ffmpeg:
        # With ffmpeg we can merge separate streams, so take the best video up to
        # the height cap. (YouTube's progressive single-file streams are only
        # ~360p, so we must NOT prefer them — that was the 360p bug.)
        video_format = (
            f"bestvideo[height<={max_height}]+bestaudio/"
            f"best[height<={max_height}]/best"
        )
    else:
        # No ffmpeg: only progressive single-file streams are usable (≈360p–720p).
        video_format = (
            f"best[ext=mp4][height<={max_height}]/"
            f"best[height<={max_height}]/best"
        )

    ydl_opts = {
        "format": video_format,
        "merge_output_format": "mp4",
        "outtmpl": dest_path,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to download video URL: {exc}")


def _save_upload(file: UploadFile) -> str:
    """Persist an uploaded file under ./uploads and return its path."""
    uploads_dir = "uploads"
    os.makedirs(uploads_dir, exist_ok=True)
    name = f"{uuid4().hex}_{file.filename}" if file.filename else f"{uuid4().hex}.mp4"
    dest = os.path.join(uploads_dir, name)
    with open(dest, "wb") as out_file:
        shutil.copyfileobj(file.file, out_file)
    return dest


def _start_video_job(video_path: str, source: str, **detection_kwargs) -> "schemas.JobStatus":
    """Register a job, run detection on a background thread, and return its status.

    detection_kwargs are forwarded to run_detection (sample_every_seconds,
    plate_only, output_fps, target_fps, dedup, ...).
    """
    job_id = uuid4().hex
    output_video_path = os.path.join("output", "video", f"{job_id}.mp4")
    output_video_url = static_url(output_video_path)
    cropped_image_dir = os.path.join("output", "image", job_id)

    JOBS[job_id] = {
        "status": "running",
        "output_video_path": output_video_path,
        "output_video_url": output_video_url,
        "error": None,
    }

    def job_runner():
        try:
            run_detection(
                video_path=video_path,
                output_video_path=output_video_path,
                cropped_image_dir=cropped_image_dir,
                source=source,
                **detection_kwargs,
            )
            JOBS[job_id]["status"] = "completed"
        except Exception as exc:
            JOBS[job_id]["status"] = "failed"
            JOBS[job_id]["error"] = str(exc)

    threading.Thread(target=job_runner, daemon=True).start()

    return schemas.JobStatus(
        job_id=job_id, status="running",
        output_video_path=output_video_path, output_video_url=output_video_url,
    )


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
    file: UploadFile | None = File(default=None),
    sample_every_seconds: float = 2.0,
    plate_only: bool = True,
):
    """Fast pass: sparse sampling + plate-only, rendered as a short timelapse."""
    if not video_path and not file:
        raise HTTPException(status_code=400, detail="Provide video_path or upload a file.")

    if file:
        video_path = _save_upload(file)

    return _start_video_job(
        video_path, video_path,
        sample_every_seconds=sample_every_seconds,
        plate_only=plate_only,
        output_fps=5,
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
def detect_video_url(
    url: str,
    sample_every_seconds: float = 2.0,
    plate_only: bool = True,
):
    """Fast pass for a URL (YouTube via yt-dlp, capped at 720p)."""
    os.makedirs("uploads", exist_ok=True)
    video_path = os.path.join("uploads", f"{uuid4().hex}.mp4")
    download_video_url(url, video_path, max_height=720)

    return _start_video_job(
        video_path, url,
        sample_every_seconds=sample_every_seconds,
        plate_only=plate_only,
        output_fps=5,
    )


@app.post("/detect/video-hq", response_model=schemas.JobStatus)
def detect_video_hq(
    video_path: str | None = None,
    file: UploadFile | None = File(default=None),
    sample_every_seconds: float = 1.0,
    output_fps: float | None = None,
    plate_only: bool = True,
    target_fps: int = 30,
    dedup: bool = True,
):
    """High-quality / full-duration pass over an uploaded file or local path.

    Tunable knobs:
      - sample_every_seconds: seconds between sampled frames. Smaller = smoother
        + more thorough + slower. Set 0 to process every frame (target_fps).
      - output_fps: rendered playback fps. None = real-time (clip spans the full
        source duration). A number gives a fixed-speed review.
      - plate_only: False also runs vehicle detection + speed (slower).
      - target_fps: frames/sec to keep when sample_every_seconds is 0.
      - dedup: report each unique plate once.
    """
    if not video_path and not file:
        raise HTTPException(status_code=400, detail="Provide video_path or upload a file.")

    if file:
        video_path = _save_upload(file)

    return _start_video_job(
        video_path, video_path,
        sample_every_seconds=(sample_every_seconds or None),
        output_fps=output_fps,
        plate_only=plate_only,
        target_fps=target_fps,
        dedup=dedup,
    )


@app.post("/detect/video-hq-url", response_model=schemas.JobStatus)
def detect_video_hq_url(
    url: str,
    sample_every_seconds: float = 1.0,
    output_fps: float | None = None,
    plate_only: bool = True,
    target_fps: int = 30,
    dedup: bool = True,
    max_height: int = 1080,
):
    """High-quality / full-duration pass over a URL (YouTube via yt-dlp).

    Same knobs as /detect/video-hq, plus max_height (download resolution).
    Note: max_height > 720 needs ffmpeg on PATH to merge YouTube's separate
    video/audio streams.
    """
    os.makedirs("uploads", exist_ok=True)
    video_path = os.path.join("uploads", f"{uuid4().hex}.mp4")
    download_video_url(url, video_path, max_height=max_height)

    return _start_video_job(
        video_path, url,
        sample_every_seconds=(sample_every_seconds or None),
        output_fps=output_fps,
        plate_only=plate_only,
        target_fps=target_fps,
        dedup=dedup,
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
