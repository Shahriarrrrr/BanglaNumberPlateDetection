from ultralytics import YOLO
import cv2
from sort import *
from finalBanglaProcess import process_plate_region
import easyocr
import numpy as np
import os
import math

# --- Detection models -------------------------------------------------------
# The plate detector was retrained with YOLO11. Prefer the OpenVINO export
# (much faster on a CPU-only Intel machine); fall back to the PyTorch weights
# when OpenVINO isn't installed or the export folder is missing.
VEHICLE_MODEL = "yolov8n.pt"
_PLATE_OPENVINO = "licensePlatemodel/best_openvino_model"
_PLATE_PT = "licensePlatemodel/best.pt"


def _resolve_plate_model():
    if os.path.isdir(_PLATE_OPENVINO):
        try:
            import openvino  # noqa: F401
            return _PLATE_OPENVINO
        except ImportError:
            pass
    return _PLATE_PT


PLATE_MODEL = _resolve_plate_model()

PIXEL_TO_METER_RATIO = 0.1
DEFAULT_OUTPUT_VIDEO_PATH = "output/video/PlatePremioSpeed.mp4"
DEFAULT_CROPPED_IMAGE_DIR = "output/image/"


def clamp_plate_box(x1, y1, x2, y2, width, height, padding=10):
    """Pad a plate box outward and clamp it to the frame so it is always valid."""
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(width, x2 + padding)
    y2 = min(height, y2 + padding)
    return x1, y1, x2, y2


def save_plate_crop(frame, box, crop_filename):
    """Save an enhanced crop of a plate box. Returns False if the box is degenerate."""
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return False

    plate_crop = frame[y1:y2, x1:x2]
    if plate_crop.size == 0:
        return False

    larger_crop = cv2.resize(plate_crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray_plate = cv2.cvtColor(larger_crop, cv2.COLOR_BGR2GRAY)
    enhanced_plate = cv2.equalizeHist(gray_plate)
    cv2.imwrite(crop_filename, enhanced_plate)
    return True


def draw_plate_box(frame, box, label, color=(0, 255, 0)):
    """Draw a bounding box with a filled label background for readability."""
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    if not label:
        return

    (text_w, text_h), baseline = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
    )
    top = max(0, y1 - text_h - baseline - 4)
    cv2.rectangle(frame, (x1, top), (x1 + text_w + 6, top + text_h + baseline + 4), color, -1)
    cv2.putText(
        frame, label, (x1 + 3, top + text_h + 2),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
    )


def plate_label(plates_text, idx):
    """Build a label from recognized license data, falling back to a generic name."""
    if plates_text and idx < len(plates_text):
        data = plates_text[idx].get("license_data")
        if data:
            return f"{data['area_english']} {data['number_english']}"
    return f"Plate {idx + 1}"


def process_video(
    video_path,
    output_video_path=DEFAULT_OUTPUT_VIDEO_PATH,
    cropped_image_dir=DEFAULT_CROPPED_IMAGE_DIR,
    target_fps=30,
    on_detection=None,
    sample_every_seconds=None,
    plate_only=False,
    dedup=True,
    output_fps=None,
):
    license_plate_detector = YOLO(PLATE_MODEL)

    # The vehicle detector + SORT tracker are only needed for speed estimation.
    # In plate_only mode we skip them entirely: roughly 2x faster per frame, and
    # they can't track a car across sparse (e.g. 2s) sampling anyway.
    vehicle_detector = None
    tracker = None
    if not plate_only:
        vehicle_detector = YOLO(VEHICLE_MODEL)
        tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

    if output_video_path:
        output_dir = os.path.dirname(output_video_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
    os.makedirs(cropped_image_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Error: Cannot open video file: {video_path}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    original_fps = int(cap.get(cv2.CAP_PROP_FPS)) or target_fps
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    # Time-based sampling (e.g. one frame every 2s) seeks straight to each
    # sampled frame so the ~26k skipped frames are never decoded. Without it we
    # fall back to the old fps-ratio skip, which still decodes every frame.
    if sample_every_seconds and sample_every_seconds > 0:
        step = max(1, round(original_fps * sample_every_seconds))
        use_seek = True
    else:
        step = max(1, round(original_fps / target_fps))
        use_seek = False

    # output_fps controls the playback speed of the rendered review video:
    #   None   -> real-time, so the clip spans the full source duration
    #             (1 frame per sampling interval; smoothness scales with sampling)
    #   number -> fixed fps (e.g. 5 = fast timelapse review)
    if output_fps is None:
        output_fps = (1.0 / sample_every_seconds) if use_seek else (original_fps / step)
    output_fps = max(0.1, output_fps)

    output_video = None
    if output_video_path:
        output_video = cv2.VideoWriter(
            output_video_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            output_fps,
            (width, height)
        )

    frame_nmr = 0
    tracked_objects = {}
    seen_plates = set()
    speed = 0.0

    reader = easyocr.Reader(["bn"])

    while True:
        if use_seek:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_nmr)
            ret, frame = cap.read()
            if not ret:
                break
        else:
            ret, frame = cap.read()
            if not ret:
                break
            frame_nmr += 1
            if frame_nmr % step != 0:
                continue

        # --- optional vehicle tracking + speed (skipped in plate_only mode) ---
        if not plate_only:
            vehicle_results = vehicle_detector(frame)[0]
            vehicle_boxes = [
                box[:5] for box in vehicle_results.boxes.data.tolist()
                if int(box[5]) in [2, 3, 5, 7]
            ]

            detections = np.array(vehicle_boxes) if vehicle_boxes else np.empty((0, 5))

            for track in tracker.update(detections):
                track_id = int(track[4])
                current_center = (int((track[0] + track[2]) / 2), int((track[1] + track[3]) / 2))
                current_time = frame_nmr / target_fps

                if track_id in tracked_objects:
                    prev_center, prev_time = tracked_objects[track_id]
                    time_diff = current_time - prev_time

                    if time_diff > 0:
                        distance_pixels = math.sqrt(
                            (current_center[0] - prev_center[0]) ** 2 +
                            (current_center[1] - prev_center[1]) ** 2
                        )
                        speed = (distance_pixels * PIXEL_TO_METER_RATIO / time_diff) * 3.6

                        cv2.rectangle(
                            frame,
                            (int(track[0]), int(track[1])),
                            (int(track[2]), int(track[3])),
                            (255, 0, 0), 2
                        )
                        cv2.putText(
                            frame, f"{speed:.1f} km/h",
                            (int(track[0]), int(track[1] - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2
                        )

                tracked_objects[track_id] = (current_center, current_time)

        # --- plate detection + OCR ------------------------------------------
        license_plates = license_plate_detector(frame)[0]
        if len(license_plates.boxes) > 0:
            plates_text = process_plate_region(frame, license_plates, speed, reader=reader)

            for idx, plate in enumerate(license_plates.boxes.data.tolist()):
                x1, y1, x2, y2, score, class_id = plate
                box = clamp_plate_box(
                    int(x1), int(y1), int(x2), int(y2), frame.shape[1], frame.shape[0]
                )

                data = plates_text[idx].get("license_data") if idx < len(plates_text) else None
                plate_key = (
                    (data["area_english"], data["number_english"]) if data else None
                )

                # Always draw so the rendered video shows every detection.
                draw_plate_box(frame, box, plate_label(plates_text, idx))

                # A plate already reported once: don't re-crop or re-record it.
                if dedup and plate_key is not None and plate_key in seen_plates:
                    continue

                crop_filename = os.path.join(cropped_image_dir, f"plate_{frame_nmr}_{idx}.jpg")
                saved = save_plate_crop(frame, box, crop_filename)

                if plate_key is not None and saved:
                    seen_plates.add(plate_key)
                    if on_detection:
                        on_detection(data, crop_filename, frame_nmr)

        if output_video is not None:
            output_video.write(frame)

        if use_seek:
            frame_nmr += step
            if total_frames and frame_nmr >= total_frames:
                break

    cap.release()
    if output_video is not None:
        output_video.release()
    cv2.destroyAllWindows()


def process_image(
    image_path,
    output_image_path=None,
    cropped_image_dir=DEFAULT_CROPPED_IMAGE_DIR,
    on_detection=None
):
    license_plate_detector = YOLO(PLATE_MODEL)

    os.makedirs(cropped_image_dir, exist_ok=True)
    if output_image_path:
        output_dir = os.path.dirname(output_image_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

    frame = cv2.imread(image_path)
    if frame is None:
        raise ValueError(f"Error: Cannot open image file: {image_path}")

    reader = easyocr.Reader(["bn"])

    license_plates = license_plate_detector(frame)[0]
    if len(license_plates.boxes) > 0:
        plates_text = process_plate_region(frame, license_plates, 0.0, reader=reader)

        for idx, plate in enumerate(license_plates.boxes.data.tolist()):
            x1, y1, x2, y2, score, class_id = plate
            box = clamp_plate_box(
                int(x1), int(y1), int(x2), int(y2), frame.shape[1], frame.shape[0]
            )

            crop_filename = os.path.join(cropped_image_dir, f"plate_image_{idx}.jpg")
            saved = save_plate_crop(frame, box, crop_filename)

            draw_plate_box(frame, box, plate_label(plates_text, idx))

            if on_detection and saved and plates_text and idx < len(plates_text):
                plate_info = plates_text[idx]
                if plate_info.get("license_data"):
                    on_detection(plate_info["license_data"], crop_filename, None)

    if output_image_path:
        cv2.imwrite(output_image_path, frame)


def process_stream(
    stream_url,
    output_video_path=None,
    cropped_image_dir=DEFAULT_CROPPED_IMAGE_DIR,
    target_fps=30,
    max_frames=None,
    on_detection=None
):
    vehicle_detector = YOLO(VEHICLE_MODEL)
    license_plate_detector = YOLO(PLATE_MODEL)
    tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

    if output_video_path:
        output_dir = os.path.dirname(output_video_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
    os.makedirs(cropped_image_dir, exist_ok=True)

    cap = cv2.VideoCapture(stream_url)
    if not cap.isOpened():
        raise ValueError(f"Error: Cannot open stream: {stream_url}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    original_fps = int(cap.get(cv2.CAP_PROP_FPS)) or target_fps
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    skip_interval = max(1, round(original_fps / target_fps))

    output_video = None
    if output_video_path:
        output_video = cv2.VideoWriter(
            output_video_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            target_fps,
            (width, height)
        )

    frame_nmr = 0
    tracked_objects = {}
    speed = 0.0
    reader = easyocr.Reader(["bn"])

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_nmr += 1
        if frame_nmr % skip_interval != 0:
            continue

        vehicle_results = vehicle_detector(frame)[0]
        vehicle_boxes = []

        for box in vehicle_results.boxes.data.tolist():
            if int(box[5]) in [2, 3, 5, 7]:
                vehicle_boxes.append(box[:5])

        detections = np.array(vehicle_boxes) if vehicle_boxes else np.empty((0, 5))
        tracked_objects_array = tracker.update(detections)

        for track in tracked_objects_array:
            track_id = int(track[4])
            current_center = (int((track[0] + track[2]) / 2), int((track[1] + track[3]) / 2))
            current_time = frame_nmr / target_fps

            if track_id in tracked_objects:
                prev_center, prev_time = tracked_objects[track_id]
                time_diff = current_time - prev_time

                if time_diff > 0:
                    distance_pixels = math.sqrt(
                        (current_center[0] - prev_center[0]) ** 2 +
                        (current_center[1] - prev_center[1]) ** 2
                    )
                    speed = (distance_pixels * PIXEL_TO_METER_RATIO / time_diff) * 3.6

                    cv2.rectangle(
                        frame,
                        (int(track[0]), int(track[1])),
                        (int(track[2]), int(track[3])),
                        (255, 0, 0), 2
                    )
                    cv2.putText(
                        frame, f"{speed:.1f} km/h",
                        (int(track[0]), int(track[1] - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2
                    )

            tracked_objects[track_id] = (current_center, current_time)

        license_plates = license_plate_detector(frame)[0]
        if len(license_plates.boxes) > 0:
            plates_text = process_plate_region(frame, license_plates, speed, reader=reader)

            for idx, plate in enumerate(license_plates.boxes.data.tolist()):
                x1, y1, x2, y2, score, class_id = plate
                box = clamp_plate_box(
                    int(x1), int(y1), int(x2), int(y2), frame.shape[1], frame.shape[0]
                )

                crop_filename = os.path.join(cropped_image_dir, f"plate_stream_{frame_nmr}_{idx}.jpg")
                saved = save_plate_crop(frame, box, crop_filename)

                draw_plate_box(frame, box, plate_label(plates_text, idx))

                if on_detection and saved and plates_text and idx < len(plates_text):
                    plate_info = plates_text[idx]
                    if plate_info.get("license_data"):
                        on_detection(plate_info["license_data"], crop_filename, frame_nmr)

        if output_video is not None:
            output_video.write(frame)

        if max_frames is not None and frame_nmr >= max_frames:
            break

    cap.release()
    if output_video is not None:
        output_video.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    process_video("assets/premiovid.mp4")
