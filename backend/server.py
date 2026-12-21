"""Single-operator recorded-video dashboard."""
from collections import deque
from dataclasses import replace
from functools import lru_cache
import logging
import json
import math
import os
import re
import shutil
from pathlib import Path
from threading import Event, RLock, Thread
import time
from typing import Literal
from uuid import uuid4

import cv2
import numpy as np

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from umpire.live import VideoAnalysis, _advance_source_frames, browser_video, list_videos, resolve_video, video_meta
from umpire.video_frames import clip_end_seconds
from umpire.midline import MiddleLineCalibration, needs_alignment, projected_halfway
from umpire.bounce import classify_contact, detect_local_contact
from umpire.delivery import BallSample
from umpire.ball_tracking import track_clip, render_tracking_clip
from umpire.camera_tracking import CameraTracking
from backend.annotation_api import make_annotation_router
from backend.bounce_review_api import make_bounce_review_router
from umpire.bounce_review import overrides_path
from umpire.tracklet_linking import primary_path
from umpire.annotation_store import FrameReader, source_key
from umpire.pitch_alignment import PitchAlignment
from umpire.flight_net import candidate_id
from umpire.learning import active_profile, missed_frames
from backend.learning_worker import LearningWorker

app = FastAPI(title="Smart Turf Umpire")
UMPIRE = VideoAnalysis()
controls = RLock()
views: dict[str, VideoAnalysis] = {}
pending = deque()
active = None
removed_path = Path("sessions/library_removed.json")
ball_annotation_root = Path("datasets/ball_annotations")
annotation_router, annotation_store, prepare_annotations, export_annotations = make_annotation_router(UMPIRE.settings, ball_annotation_root)
app.include_router(annotation_router)


def hidden_videos():
    return set(json.loads(removed_path.read_text(encoding="utf-8"))) if removed_path.exists() else set()


def view(video_id, *, verify=True):
    if video_id not in views:
        analysis = VideoAnalysis(UMPIRE.settings)
        analysis.select_video(video_id, verify=verify)
        views[video_id] = analysis
    elif verify:
        # The library lists headers cheaply. Check only the selected recording.
        analysis = views[video_id]
        analysis.meta = video_meta(analysis.video_path)
    return views[video_id]


def summary(state):
    deliveries = state["deliveries"]
    return {
        "deliveries": len(deliveries),
        "legal": sum(d["outcome"] == "LEGAL" for d in deliveries),
        "no_ball": sum(d["outcome"] == "NO_BALL" for d in deliveries),
        "low_confidence": sum(d.get("prediction_status") == "provisional" for d in deliveries),
        "unobservable": sum(d.get("contact_status") == "unobservable" for d in deliveries),
        "failures": int(bool(state["error"])),
        "unresolved": sum(d.get("evidence_outcome", d["outcome"]) == "REVIEW" for d in deliveries),
    }


def provisional_contact(row, calibration):
    """Use the registered image geometry and the saved measured ball samples."""
    line = row.get("middle_line_at_contact")
    if not (calibration.verified and line and row.get("prediction_geometry") == "registered"
            and row.get("release_verified_frame") is not None):
        return None
    trajectory = row.get("trajectory", ())
    fps = row.get("frame_rate")
    if not fps or not trajectory:
        return None
    samples = [BallSample(t["frame"], *t["center"], t["confidence"], *t["size"], t["source"])
               for t in trajectory]
    bounce = detect_local_contact(samples, fps, row.get("candidate"), provisional=True)
    if bounce is None:
        return None
    offset = np.asarray(line[0]) - calibration.p1
    if not np.allclose(np.asarray(line[1]) - calibration.p2, offset):
        return None
    aligned = replace(calibration, p1=line[0], p2=line[1],
                      pitch=(np.asarray(calibration.pitch) + offset).tolist() if calibration.pitch is not None else None,
                      bowler_reference=(np.asarray(calibration.bowler_reference) + offset).tolist())
    position = aligned.normalized_ground_contact(bounce.point)
    if position is None or not 0 <= position[1] <= 1:
        return None
    bounce.uncertainty_px += 3
    bounce.extra_uncertainty_px += 3
    decision = classify_contact(aligned, bounce)
    fields = ("signed_px", "distance_px", "uncertainty_px", "decision_boundary",
              "pitch_status", "pitch_boundary_signed_px", "pitch_uncertainty_px",
              "limiting_pitch_clearance_px", "normalized_pitch_contact", "calibration_band_px")
    data = decision.to_dict()
    return {**{key: data.get(key) for key in fields}, "bounce_frame": bounce.frame,
            "bounce_point": bounce.point.round(1).tolist(),
            "bounce_time_s": round(float(np.interp(bounce.time_s * fps,
                               [t["frame"] for t in trajectory], [t["time_s"] for t in trajectory])), 3),
            "contact_evidence_type": "credible_unconfirmed_contact"}


def with_decision_modes(review):
    """Derive a prototype prediction from saved measurements, without inference."""
    if review["status"] != "finished" or review.get("decision_policy") != "first_contact_only":
        return review
    try:
        tolerance = float(os.environ.get("TURF_DECISION_TOLERANCE_PX", "1"))
    except ValueError:
        tolerance = 1.0
    if not math.isfinite(tolerance) or tolerance < 0:
        tolerance = 1.0
    convention = review.get("line_convention")
    calibration = None
    saved_rows = {}
    if review.get("session_dir"):
        folder = Path(review["session_dir"])
        if (folder / "calibration.json").is_file():
            calibration = MiddleLineCalibration.load(folder / "calibration.json")
            convention = convention or calibration.line_convention
        if calibration and any(row.get("candidate") and row.get("bounce_point") is None
                               for row in review["deliveries"]) and (folder / "decisions.json").is_file():
            saved = json.loads((folder / "decisions.json").read_text(encoding="utf-8"))
            if saved.get("video") == review.get("video_id"):
                saved_rows = {d["delivery"]: d for d in saved["deliveries"]}
    deliveries = []
    for original in review["deliveries"]:
        contact = None
        if (calibration and original["outcome"] == "REVIEW" and original.get("bounce_point") is None
                and original.get("reason") == "A gap in the approach or rebound could hide the first contact"):
            contact = provisional_contact(saved_rows.get(original["delivery"], {}), calibration)
        row = {**original, **contact} if contact else original
        prediction = None
        signed = row.get("signed_px")  # Positive toward the bowler.
        edge = row.get("pitch_boundary_signed_px")
        if (row.get("bounce_point") is not None
                and signed is not None and math.isfinite(signed)
                and row.get("decision_boundary") in {"pitch", "middle_line"}):
            if edge is not None and edge < 0:
                prediction = ("NO_BALL", "NO-BALL", "Best estimate is beyond a calibrated sideline.")
            elif signed > tolerance:
                prediction = ("NO_BALL", "NO-BALL", "Best estimate is on the bowler’s side.")
            elif signed < -tolerance and edge is not None and edge > 0:
                prediction = ("LEGAL", "FAIR DELIVERY", "Best estimate is on the batter’s side and inside both sidelines.")
            elif abs(signed) <= tolerance:
                if convention == "no_ball":
                    prediction = ("NO_BALL", "NO-BALL", "Configured exact-line policy.")
                elif convention == "legal" and edge is not None and edge > 0:
                    prediction = ("LEGAL", "FAIR DELIVERY", "Configured exact-line policy.")
                else:
                    prediction = ("REVIEW", "UNDETERMINED", "Best estimate is within the decision tolerance.")
        no_bounce_fallback = (
            prediction is None and row["outcome"] == "REVIEW"
            and row.get("bounce_frame") is None and row.get("bounce_point") is None
            and row.get("release_verified_frame") is not None
            and row.get("decision_boundary") not in {"alignment", "calibration"}
        )
        if no_bounce_fallback:
            prediction = ("LEGAL", "FAIR DELIVERY",
                          "Prototype rule: no confirmed first bounce, so FAIR applies. Full toss unverified.")
        item = dict(original, decision_tolerance_px=tolerance)
        measurement = {}
        if row.get("uncertainty_px") is not None and row.get("calibration_band_px") is not None:
            measurement["contact_measurement_uncertainty_px"] = round(
                max(0, row["uncertainty_px"] - row["calibration_band_px"]), 1)
        if not contact:
            item.update(measurement)
        if prediction and prediction[0] != row["outcome"]:
            outcome, label, reason = prediction
            item["prototype_prediction"] = dict(outcome=outcome, outcome_label=label,
                                                prediction_status="unresolved" if outcome == "REVIEW" else "provisional",
                                                provisional=outcome != "REVIEW",
                                                prediction_reason=reason, **(contact or {}), **measurement)
            if no_bounce_fallback:
                item["prototype_prediction"]["prediction_basis"] = "no_confirmed_bounce_rule"
        deliveries.append(item)
    return dict(review, deliveries=deliveries,
                replay_calibration=calibration.to_dict() if calibration else None)


def saved_result(video_id, result_key, interval=None):
    if result_key is None:
        return None, None
    for path in sorted(Path("sessions").glob("turf_analysis_*/decisions.json"), reverse=True):
        stamp = path.stat().st_mtime_ns
        if path not in saved_results or saved_results[path][0] != stamp:
            try:
                saved_results[path] = (stamp, json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        data = saved_results[path][1]
        if (data.get("video") == video_id and data.get("prediction_format") == "release-v3"
                and data.get("result_key") == result_key
                and data.get("progress") == 1 and not data.get("error")
                and (interval is None or data.get("interval") == interval)):
            return path, data
    return None, None


saved_results = {}


def video_state(video_id, *, verify=True):
    source = view(video_id, verify=verify)
    state = source.state()
    if not state["session_dir"]:
        path, result = saved_result(video_id, source.result_key())
        if result is not None:
            deliveries = []
            for delivery in reversed(result["deliveries"]):
                item = dict(delivery)
                item["evidence"] = [f.stem.split("_", 2)[2]
                                    for f in path.parent.glob(f"delivery_{item['delivery']}_*.jpg")]
                deliveries.append(item)
            state.update(session_dir=str(path.parent), frames_processed=result["frames_processed"],
                         interval=result["interval"],
                         delivery_count=len(deliveries), deliveries=deliveries,
                         dense_frames=result.get("dense_frames",0), scan_frames=result.get("scan_frames",0),
                         error=result.get("error"), progress=result.get("progress", 1))
    state["queued"] = any(item.video_id == video_id for item in pending)
    state["summary"] = summary(state)
    return state


def run_queue():
    global active
    while True:
        with controls:
            if not pending:
                active = None
                return
            request = pending.popleft()
            active = request.video_id
            analysis = views[active]
            try:
                analysis.start(active, start_frame=request.start_frame, end_frame=request.end_frame)
            except Exception as exc:
                analysis.error = str(exc)
                continue
        analysis._thread.join()
        if analysis.pipeline is not None:
            analysis.pipeline.detectors = None
app.mount("/app", StaticFiles(directory="frontend", html=True), name="frontend")


class Selection(BaseModel):
    video_id: str


class Still(Selection):
    time_s: float = Field(default=0, ge=0)


class PitchCorners(Selection):
    pitch: tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]


class Line(PitchCorners):
    reference_frame: int | None = Field(default=None, ge=0)
    frame_key: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")
    line: tuple[tuple[float, float], tuple[float, float]]
    pitch_complete: bool = False
    venue_line_confirmed: bool = False
    release_point: tuple[float, float] | None = None
    batsman_point: tuple[float, float] | None = None
    verified: bool = False
    line_convention: Literal["review", "legal", "no_ball"] = "review"
    band_px: float = Field(default=6, ge=0, le=100)


class Interval(Selection):
    start_frame: int = Field(default=0, ge=0)
    end_frame: int | None = Field(default=None, gt=0)


class Batch(BaseModel):
    video_ids: list[str]


@app.exception_handler(ValueError)
async def invalid_request(request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=400)


@app.get("/")
def dashboard():
    return RedirectResponse("/app/")


@app.get("/api/umpire/videos")
def library():
    with controls:
        items = []
        hidden = hidden_videos()
        for item in list_videos(UMPIRE.settings):
            if item["id"] in hidden:
                continue
            status = video_state(item["id"], verify=False)
            item.update(status["video_meta"])
            calibration = status["calibration"] or {}
            calibrated = (calibration.get("verified") and calibration.get("venue_line_confirmed")
                          and not calibration.get("projected_rule") and calibration.get("pitch")
                          and calibration.get("release_point") and calibration.get("batsman_point"))
            label = ("Queued" if status["queued"] else "Paused" if status["paused"] and status["running"]
                     else "Processing" if status["running"] else "Failed" if status["error"]
                     else "Finished" if status["frames_processed"] else
                     "Ready" if calibrated else "Needs calibration")
            items.append(dict(item, status=label, **status["summary"]))
        return items


@app.post("/api/umpire/remove")
def remove(payload: Selection):
    """Hide a recording from the library while preserving its source file."""
    with controls:
        resolve_video(UMPIRE.settings, payload.video_id)
        if payload.video_id == active or any(item.video_id == payload.video_id for item in pending):
            raise ValueError("Wait for this recording to finish before removing it")
        hidden = hidden_videos() | {payload.video_id}
        removed_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = removed_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(sorted(hidden)), encoding="utf-8")
        temporary.replace(removed_path)
        return {"removed": payload.video_id}


@app.post("/api/umpire/upload")
def upload(file: UploadFile = File(...)):
    with controls:
        return UMPIRE.upload(file.filename or "", file.file)


@app.post("/api/umpire/ball-annotation")
def old_annotation_client():
    raise HTTPException(409, "Refresh the annotation page to use exact source frames. Your existing labels are saved.")


@app.get("/api/umpire/ball-annotations")
def ball_annotation_stats():
    rows = annotation_store.records()
    positives = sum(row["kind"] == "ball" for row in rows)
    return {"total": len(rows), "ball": positives, "no_ball": len(rows) - positives}


@app.get("/api/umpire/ball-annotations/export.zip")
def export_ball_annotations():
    return export_annotations(prepare_annotations()["id"])


@app.get("/api/umpire/video")
def media(video_id: str, playback: bool = False):
    path = resolve_video(UMPIRE.settings, video_id)
    if playback:
        path = browser_video(path)
    return FileResponse(path, media_type="video/webm" if path.suffix.lower() == ".webm" else "video/mp4")


@app.post("/api/umpire/select")
def select(payload: Selection):
    with controls:
        return video_state(payload.video_id)


@app.get("/api/umpire/state")
def state(video_id: str | None = None):
    with controls:
        return video_state(video_id) if video_id else UMPIRE.state()


@app.post("/api/umpire/calibration/still")
def still(payload: Still):
    with controls:
        if payload.video_id == camera.video_id:
            if not camera_frames:
                raise ValueError("No camera frame is available")
            camera._still_jpeg = camera_frames[-1][1]
            camera._still = cv2.imdecode(np.frombuffer(camera._still_jpeg, np.uint8), cv2.IMREAD_COLOR)
            camera._still_meta = {"frame": 0, "video_id": camera.video_id}
            return camera._still_meta
        return view(payload.video_id).capture_still(payload.video_id, time_s=payload.time_s)


@app.post("/api/umpire/calibration/halfway")
def halfway_preview(payload: PitchCorners):
    try:
        return {"line": projected_halfway(payload.pitch)}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/umpire/calibration")
def calibrate(payload: Line):
    with controls:
        if any(job["video_id"] == payload.video_id and job["status"] in {"queued", "processing", "cancelling"}
               for job in tracking_jobs.values()):
            raise ValueError("Wait for ball tracking to finish before changing this calibration")
        if payload.video_id == camera.video_id:
            if not camera_frames:
                raise ValueError("Connect the camera and capture a calibration frame")
            if live_tracking and live_tracking.active:
                raise ValueError("Stop live tracking before recalibrating")
            return camera.set_calibration(payload.model_dump())
        if any(item.video_id == payload.video_id for item in pending):
            raise ValueError("Calibration cannot change while this recording is queued")
        return view(payload.video_id).set_calibration(payload.model_dump())


def enqueue(requests):
    global active
    with controls:
        waiting = {item.video_id for item in pending}
        for request in requests:
            if request.video_id in hidden_videos():
                raise ValueError("This recording was removed from the library")
            analysis = view(request.video_id)
            if request.video_id in waiting or request.video_id == active:
                raise ValueError("This recording is already processing or queued")
            calibration = analysis.calibration
            if (not calibration or not calibration.verified or calibration.pitch is None
                    or calibration.batsman_point is None or calibration.release_point is None):
                raise ValueError(f"Save a verified middle line and four pitch corners in {analysis.video_path.name} first")
        new_requests = []
        for request in requests:
            analysis = view(request.video_id)
            interval = [request.start_frame, request.end_frame or analysis.meta["frames"]]
            _, cached = saved_result(request.video_id, analysis.result_key(), interval)
            if cached:
                continue
            new_requests.append(request)
        pending.extend(new_requests)
        if active is None and pending:
            active = pending[0].video_id
            Thread(target=run_queue, daemon=True).start()
        return len(new_requests)


@app.post("/api/umpire/start")
def start(payload: Interval):
    raise HTTPException(410, "Use the timestamped REVIEW action")


@app.post("/api/umpire/batch")
def batch(payload: Batch):
    raise HTTPException(410, "Use REVIEW for one playback timestamp at a time")


@app.post("/api/umpire/pause")
def pause(payload: Selection):
    with controls:
        return view(payload.video_id).pause()


@app.post("/api/umpire/resume")
def resume(payload: Selection):
    with controls:
        return view(payload.video_id).resume()


def jpeg(data):
    if data is None:
        raise HTTPException(404, "No frame available")
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


LOOKBACK = 20
camera = VideoAnalysis(UMPIRE.settings)
camera.video_id = "live-camera"
camera_frames = deque()
camera_stop = None
camera_error = None
live_tracking = None
ModelName = Literal["y26", "round8-best", "local-transfer", "adaptive"]
CAMERA_VIEWS = Path("results/camera_views_01/run/weights/best.pt")
REVIEW_MODELS = {
    "y26": Path("models/yolo26s.pt"),
    "round8-best": Path("results/ball_training/round8_20261215/weights/best.pt"),
    "local-transfer": Path("results/transfer_trial_01/run/weights/best.pt"),
}
TRACKING_MODELS = REVIEW_MODELS


def _local_candidate_available(path=None):
    path = path or TRACKING_MODELS["local-transfer"]
    try:
        lineage = json.loads(path.with_suffix(".training.json").read_text(encoding="utf-8"))
        return (path.is_file() and source_key(path) == lineage["checkpoint_sha256"]
                and source_key(TRACKING_MODELS["round8-best"]) == lineage["starting_checkpoint_sha256"])
    except (OSError, KeyError, ValueError, TypeError):
        return False


@app.get("/api/umpire/tracking-models")
def available_tracking_models():
    local = _local_candidate_available()
    return {"local_transfer": local, "adaptive": local and _local_candidate_available(CAMERA_VIEWS),
            "flight_net":bool(candidate_id())}


def _model_path(model):
    if model == "adaptive":
        if not _local_candidate_available(CAMERA_VIEWS):
            raise ValueError("The camera-augmented detector is missing or does not match its training record.")
        model = "local-transfer"
    if model == "local-transfer" and not _local_candidate_available():
        raise ValueError("The local detector is missing or does not match its training record.")
    return TRACKING_MODELS[model].resolve()


def _recovery_path(model, focused):
    return TRACKING_MODELS["y26"].resolve() if model in ("local-transfer", "adaptive") and focused else None


def tracking_profile(model):
    path = _model_path(model)
    if model == "adaptive":
        return active_profile()
    return path, {"version": "fixed", "filter": None}


review_log = logging.getLogger(__name__)
reviews = {}
review_keys = {}
review_queue = deque()
active_reviews = {}
review_worker = None
tracking_jobs = {}
tracking_cancels = {}


class CameraInput(BaseModel):
    device: int = Field(default=0, ge=0, le=16)


class Review(Selection):
    model: ModelName = "y26"
    scope: Literal["window", "recording", "clip"] = "window"
    fresh: bool = False
    time_s: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    start_s: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    end_s: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    camera_after_s: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class TrackingOptions(BaseModel):
    model: ModelName = "y26"
    color_mode: Literal["lime", "any"] = "any"
    small_ball_search: bool = True
    flight_net: bool = False

    def flight_checkpoint(self):
        if not self.flight_net:
            return None
        checkpoint=candidate_id()
        if not checkpoint or not self.small_ball_search:
            raise ValueError("Three-frame recovery requires the trained candidate and focused searches.")
        return checkpoint


class BallTrackingRequest(TrackingOptions):
    video_id: str
    use_calibration: bool = True
    line_revision: str | None = None
    start_s: float = Field(ge=0, allow_inf_nan=False)
    end_s: float = Field(gt=0, allow_inf_nan=False)
    trajectory_mode: Literal["smooth", "raw"] = "smooth"


class TrackingRenderRequest(BaseModel):
    trajectory_mode: Literal["smooth", "raw"] = "smooth"


class TrackingFeedbackRequest(BaseModel):
    rating: Literal["good", "needs_correction"]
    note: str = Field(default="", max_length=1000)


def _run_ball_tracking(job, cancelled, source_path, checkpoint, output_path, meta, settings):
    with controls:
        job["status"] = "processing"
        job["started_at"] = time.monotonic()

    def update_progress(done, total, detections, stage="tracking"):
        with controls:
            job["processed_frames"] = done
            job["total_frames"] = total
            job["candidate_detections"] = detections
            job["stage"] = stage

    def show_contact(contact):
        if contact.get("unverified_play"):
            return
        with controls:
            job["preview"] = contact

    try:
        matched_profile = job["model"] in TRACKING_MODELS or job["model"] == "adaptive"
        image_size = 960 if matched_profile else settings.ball_imgsz
        confidence = 0.10 if matched_profile else settings.ball_conf
        with controls:
            job.update(image_size=image_size, confidence=confidence)
        result = track_clip(
            Path(source_path), job["start_frame"], job["end_frame"], Path(checkpoint),
            Path(output_path), meta["fps"], image_size, confidence,
            settings.device, cancelled, update_progress, color_mode=job["color_mode"],
            small_ball_search=job["small_ball_search"],
            trajectory_mode=job["trajectory_mode"],
            release_point=(job.get("calibration") or {}).get("release_point"),
            calibration=job.get("calibration"), on_contact=show_contact,
            recovery_checkpoint=_recovery_path(job["model"], job["small_ball_search"]),
            fallback_checkpoint=CAMERA_VIEWS if job.get("fallback_checkpoint_sha256") else None,
            review_filter=job.get("review_filter"),
            flight_checkpoint=job.get("flight_checkpoint_sha256"),
        )
        if not cancelled.is_set():
            with controls:
                job["stage"] = "encoding"
            browser_video(Path(output_path))
        with controls:
            if cancelled.is_set():
                Path(output_path).unlink(missing_ok=True)
                job.update(status="cancelled")
            else:
                job.update(status="finished", **result,
                           video_url=f"/api/umpire/tracking/{job['id']}/video")
                job["seconds"] = round(time.monotonic() - job["started_at"], 2)
                if job.get("missing_tail_frames"):
                    job["end_frame"] = job["start_frame"] + job["processed_frames"]
                    job["end_s"] = job["end_frame"] / meta["fps"]
            tracking_result_path = Path(output_path).parent / f"{job['id']}.json"
            tracking_result_path.write_text(json.dumps(job), encoding="utf-8")
    except Exception as exc:
        with controls:
            if cancelled.is_set():
                job.update(status="cancelled")
            else:
                job.update(status="failed", error=str(exc))
            tracking_result_path = Path(output_path).parent / f"{job['id']}.json"
            tracking_result_path.write_text(json.dumps(job), encoding="utf-8")
        Path(output_path).unlink(missing_ok=True)


@app.post("/api/umpire/tracking")
def request_ball_tracking(payload: BallTrackingRequest):
    learning.foreground()
    if payload.video_id == camera.video_id:
        raise ValueError("Ball tracking needs a recorded or uploaded clip")
    source = view(payload.video_id)
    if not source.meta["frames"] or not source.meta["fps"]:
        raise ValueError("This recording has no readable video frames")
    end_s = clip_end_seconds(source.meta, payload.end_s)
    if end_s <= payload.start_s:
        raise ValueError("The clip end must be later than its start")
    if end_s - payload.start_s < 0.5:
        raise ValueError("Select at least half a second of video")
    checkpoint, profile = tracking_profile(payload.model)
    if not checkpoint.is_file():
        raise ValueError(f"YOLO {payload.model.upper()} checkpoint is missing: {checkpoint}")

    start_frame = max(0, math.floor(payload.start_s * source.meta["fps"]))
    end_frame = min(source.meta["frames"], math.ceil(end_s * source.meta["fps"]))
    job_id = uuid4().hex
    output_path = Path("sessions") / "tracking_runs" / f"ball_track_{job_id}.mp4"
    saved = source.calibration if payload.use_calibration else None
    if payload.line_revision and (not saved or payload.line_revision != saved.line_revision):
        raise ValueError("The saved no-ball line changed. Reload the video and check Step 3.")
    if saved and saved.source_sha256 and saved.source_sha256 != source_key(source.video_path):
        raise ValueError("The recording changed. Mark the pitch on a new frame in Step 3.")
    geometry, issue = None, None
    if saved and saved.verified and saved.pitch:
        try:
            if saved.image_size != [source.meta["width"], source.meta["height"]]:
                raise ValueError("Camera resolution changed. Verify the four pitch corners again.")
            geometry = saved.for_manual_line().to_dict()
        except ValueError as exc:
            if payload.line_revision:
                raise
            issue = str(exc)
    job = {
        "id": job_id, "video_id": payload.video_id, "model": payload.model,
        "fps": source.meta["fps"],
        "checkpoint_sha256": source_key(checkpoint),
        "source_sha256": source_key(source.video_path),
        "learning_version": profile["version"], "review_filter": profile["filter"],
        "color_mode": payload.color_mode,
        "small_ball_search": payload.small_ball_search,
        "flight_net":payload.flight_net,"flight_checkpoint_sha256":payload.flight_checkpoint(),
        "trajectory_mode": payload.trajectory_mode,
        "start_s": payload.start_s, "end_s": end_s,
        "start_frame": start_frame, "end_frame": end_frame,
        "status": "queued", "processed_frames": 0,
        "total_frames": end_frame - start_frame, "candidate_detections": 0,
        "requested_at": time.time(),
        "use_calibration": payload.use_calibration,
        "source_calibration": saved.to_dict() if saved else None,
        "calibration": geometry, "calibration_issue": issue,
        "rule_basis": "manual_line" if geometry else "tracking_only",
    }
    cancelled = Event()
    with controls:
        if live_tracking and live_tracking.active:
            raise ValueError("Stop live tracking before processing a recording")
        recovery = _recovery_path(payload.model, payload.small_ball_search)
        if recovery:
            job["recovery_checkpoint_sha256"] = source_key(recovery)
        if payload.model == "adaptive" and payload.small_ball_search:
            job["fallback_checkpoint_sha256"] = source_key(CAMERA_VIEWS)
            job["fallback_confidence"] = .20
        tracking_jobs[job_id] = job
        tracking_cancels[job_id] = cancelled
        output_path.parent.mkdir(parents=True,exist_ok=True)
        (output_path.parent / f"{job_id}.json").write_text(json.dumps(job),encoding="utf-8")
    Thread(target=_run_ball_tracking,
           args=(job, cancelled, source.video_path, checkpoint, output_path,
                 dict(source.meta), source.settings), daemon=True).start()
    return dict(job)


@app.get("/api/umpire/tracking/active")
def active_ball_tracking():
    with controls:
        return [dict(job) for job in tracking_jobs.values() if job["status"] in {"queued","processing","cancelling"}]


@app.get("/api/umpire/tracking/latest")
def latest_ball_tracking(video_id: str):
    result_dir = Path("sessions") / "tracking_runs"
    # This folder also contains bounce and override JSON sidecars. Only the
    # UUID-named files are tracking jobs; a bounce sidecar can be a JSON list.
    job_paths = (path for path in result_dir.glob("*.json")
                 if re.fullmatch(r"[0-9a-f]{32}", path.stem))
    for result_path in sorted(job_paths, key=lambda path: path.stat().st_mtime_ns, reverse=True):
        try:
            job = json.loads(result_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(job, dict):
            continue
        if job.get("video_id") == video_id and job.get("status") == "finished":
            job.pop("start_frame", None)
            job.pop("end_frame", None)
            return job
    raise HTTPException(404, "No completed tracking run for this clip")


@app.get("/api/umpire/tracking/{tracking_id}")
def ball_tracking_status(tracking_id: str):
    with controls:
        job = tracking_jobs.get(tracking_id)
        snapshot = dict(job) if job is not None else None
    if snapshot is None:
        result_path = Path("sessions") / "tracking_runs" / f"{tracking_id}.json"
        if not result_path.is_file():
            raise HTTPException(404, "Tracking run not found")
        try:
            snapshot = json.loads(result_path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            raise HTTPException(500, "Tracking result could not be read") from exc
        if snapshot.get("status") in {"queued","processing","cancelling"}:
            snapshot.update(status="failed",error="The service restarted during this run. Start tracking again; saved recordings are preserved.")
    snapshot.pop("start_frame", None)
    snapshot.pop("end_frame", None)
    return snapshot


def _tracking_feedback_path(tracking_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", tracking_id):
        raise HTTPException(404, "Tracking result not found")
    return Path("sessions/tracking_feedback") / f"{tracking_id}.json"


def _review_gaps(job, trace):
    key = job.get("source_sha256")
    if key and (annotation_store.recording_role(key) or {}).get("role") == "test":
        return []
    fps = job.get("fps") or getattr(view(job["video_id"], verify=False), "meta", {}).get("fps", 30)
    verified = {r["frame"] for r in annotation_store.records()
                if r.get("frame_exact") and key and r.get("source_key") == key}
    return missed_frames(trace, fps, events=job.get("bounce_events", ()),
                         calibration=job.get("calibration"), verified=verified)


@app.get("/api/umpire/tracking/{tracking_id}/feedback")
def get_tracking_feedback(tracking_id: str):
    path = _tracking_feedback_path(tracking_id)
    job = ball_tracking_status(tracking_id)
    record = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"rating": None, "note": ""}
    trace = Path("sessions/tracking_runs") / f"ball_track_{tracking_id}.tracks.jsonl"
    if job["status"] == "finished" and trace.is_file():
        record["gaps"] = _review_gaps(job, trace)
    return record


@app.post("/api/umpire/tracking/{tracking_id}/feedback")
def save_tracking_feedback(tracking_id: str, payload: TrackingFeedbackRequest):
    path = _tracking_feedback_path(tracking_id)
    job = ball_tracking_status(tracking_id)
    if job["status"] != "finished":
        raise ValueError("Finish tracking before reviewing its result")
    trace = Path("sessions/tracking_runs") / f"ball_track_{tracking_id}.tracks.jsonl"
    if not trace.is_file() or not trace.stat().st_size:
        raise ValueError("The saved detection trace is unavailable; analyze the clip again")
    source = view(job["video_id"])
    earlier = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    if job.get("source_sha256") and job["source_sha256"] != source_key(source.video_path):
        raise ValueError("The recording changed after tracking. Analyze it again before rating.")
    record = {
        "tracking_id": tracking_id,
        "source_tracking_id": job.get("source_tracking_id", tracking_id),
        "video_id": job["video_id"],
        "source_sha256": source_key(source.video_path),
        "model": job["model"],
        "checkpoint_sha256": job.get("checkpoint_sha256"),
        "start_s": job["start_s"], "end_s": job["end_s"],
        "trace_sha256": source_key(trace),
        "gaps": _review_gaps(job, trace),
        "rating": payload.rating, "note": payload.note.strip(),
        "created_at": earlier.get("created_at", time.time()) if earlier else time.time(),
        "updated_at": time.time(),
        "meaning": "Tracking quality only. Detector training and validation require verified frame labels.",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with controls:
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
        temporary.replace(path)
    return record


def _run_tracking_render(job, cancelled, source_path, trace_path, output_path, meta):
    started = time.perf_counter()
    with controls:
        job.update(status="processing", stage="rendering")
    try:
        shutil.copy2(trace_path, output_path.with_suffix(".tracks.jsonl"))
        if overrides_path(trace_path).is_file():
            shutil.copy2(overrides_path(trace_path),overrides_path(output_path.with_suffix(".tracks.jsonl")))
        rows = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
        confirmed = {primary_path(row) for row in rows if primary_path(row) is not None}
        alignment = None
        geometry = job.get("calibration")
        if needs_alignment(geometry):
            if job.get("source_sha256") and job["source_sha256"] != source_key(source_path):
                raise ValueError("Source changed since detection. Analyze this recording again.")
            reader = FrameReader()
            try:
                reference = reader.read(source_path, geometry.get("reference_frame", 0))
                alignment = PitchAlignment(reference, geometry)
            finally:
                reader.close()
        tracked, stats = render_tracking_clip(source_path, rows[0]["frame"], output_path.with_suffix(".tracks.jsonl"),
            output_path, meta["fps"], meta["width"], meta["height"], confirmed, cancelled,
            trajectory_mode=job["trajectory_mode"], saved_events=job.get("bounce_events"), alignment=alignment)
        if not cancelled.is_set():
            with controls:
                job.update(stage="encoding", processed_frames=len(rows))
            browser_video(output_path)
        with controls:
            if cancelled.is_set():
                job.update(status="cancelled")
                output_path.unlink(missing_ok=True)
            else:
                job.update(status="finished", tracked_frames=tracked, **stats,
                    seconds=round(time.perf_counter()-started,2), renderer_version="full-flight-v5",
                    video_url=f"/api/umpire/tracking/{job['id']}/video")
    except Exception as exc:
        with controls:
            job.update(status="cancelled" if cancelled.is_set() else "failed", error=str(exc))
        output_path.unlink(missing_ok=True)
    with controls:
        (output_path.parent / f"{job['id']}.json").write_text(json.dumps(job), encoding="utf-8")


@app.post("/api/umpire/tracking/{tracking_id}/render")
def redraw_ball_tracking(tracking_id: str, payload: TrackingRenderRequest):
    if not re.fullmatch(r"[0-9a-f]{32}", tracking_id):
        raise HTTPException(404, "Tracking result not found")
    previous = ball_tracking_status(tracking_id)
    if previous["status"] != "finished":
        raise ValueError("Wait for tracking to finish before updating its trail")
    folder = Path("sessions/tracking_runs")
    trace = folder / f"ball_track_{tracking_id}.tracks.jsonl"
    if not trace.is_file() or not trace.stat().st_size:
        raise ValueError("This old result has no saved detections. Run tracking again once.")
    source = view(previous["video_id"])
    job_id = uuid4().hex
    job = {**previous, "id":job_id, "status":"queued", "stage":"rendering",
           "trajectory_mode":payload.trajectory_mode, "source_tracking_id":tracking_id,
           "inference_reused":True, "processed_frames":0, "requested_at":time.time()}
    for field in ("video_url", "smoother", "interpolated_positions", "rejected_trajectory_spikes"):
        job.pop(field, None)
    cancelled = Event()
    with controls:
        tracking_jobs[job_id] = job
        tracking_cancels[job_id] = cancelled
        (folder / f"{job_id}.json").write_text(json.dumps(job),encoding="utf-8")
    Thread(target=_run_tracking_render, args=(job,cancelled,source.video_path,trace,
        folder / f"ball_track_{job_id}.mp4",dict(source.meta)), daemon=True).start()
    return dict(job)


@app.post("/api/umpire/tracking/{tracking_id}/cancel")
def cancel_ball_tracking(tracking_id: str):
    with controls:
        job = tracking_jobs.get(tracking_id)
        if job is None:
            raise HTTPException(404, "Tracking run not found")
        if job["status"] in {"queued", "processing"}:
            tracking_cancels[tracking_id].set()
            job["status"] = "cancelling"
        return dict(job)


@app.get("/api/umpire/tracking/{tracking_id}/video")
def ball_tracking_video(tracking_id: str):
    with controls:
        job = tracking_jobs.get(tracking_id)
        if job is not None and job.get("status") != "finished":
            raise HTTPException(404, "Annotated tracking video is not ready")
        source_path = Path("sessions") / "tracking_runs" / f"ball_track_{tracking_id}.mp4"
    if not source_path.is_file():
        raise HTTPException(404, "Annotated tracking video was not found")
    return FileResponse(browser_video(source_path), media_type="video/mp4",
                        filename=f"ball_tracking_{tracking_id}.mp4")


app.include_router(make_bounce_review_router(UMPIRE.settings,ball_tracking_status))


def capture_camera(device, stop):
    global camera_error
    cap = cv2.VideoCapture(device, cv2.CAP_FFMPEG, [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000,
    ]) if isinstance(device, str) else cv2.VideoCapture(device)
    try:
        if not cap.isOpened():
            raise ValueError("Camera could not be opened")
        last = 0.0
        while not stop.is_set():
            ok, frame = cap.read()
            now = time.monotonic()
            if not ok:
                raise ValueError("Camera interrupted. Reconnect and refill the buffer.")
            height, width = frame.shape[:2]
            scale = min(1, 1920 / width, 1080 / height)
            size = (max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2))
            if size != (width, height):
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            with controls:
                if stop.is_set():
                    return
                if live_tracking and live_tracking.active:
                    # Cold CUDA initialization can stall capture before any
                    # measurement exists. Start from a fresh frame afterwards.
                    if last and now-last > .25 and live_tracking.snapshot()["status"] == "running":
                        live_tracking.stop("Camera interrupted. Check the pitch and restart tracking.")
                    else:
                        live_tracking.submit(now, frame)
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                continue
            with controls:
                if stop.is_set():
                    return
                if last and (now - last > .25 or size != (camera.meta.get("width"), camera.meta.get("height"))):
                    camera_frames.clear()
                if camera.calibration and list(size) != camera.calibration.image_size:
                    camera.calibration = None
                    camera._still_meta = {}
                last = now
                camera.meta = {"width": frame.shape[1], "height": frame.shape[0]}
                camera_frames.append((now, encoded.tobytes()))
                while len(camera_frames) > 1 and camera_frames[1][0] <= now - LOOKBACK:
                    camera_frames.popleft()
    except Exception as exc:
        with controls:
            if not stop.is_set():
                camera_error = str(exc)
                camera_frames.clear()
                if live_tracking:
                    live_tracking.stop(camera_error)
    finally:
        cap.release()


def camera_status():
    with controls:
        seconds = camera_frames[-1][0] - camera_frames[0][0] if camera_frames else 0
        fresh = bool(camera_frames and time.monotonic() - camera_frames[-1][0] < .25)
        return {"buffer_seconds": min(LOOKBACK, round(seconds, 2)),
                "connected": camera_stop is not None, "fresh": fresh,
                "tracking": live_tracking.snapshot() if live_tracking else None,
                "ready": fresh and seconds >= LOOKBACK, "error": camera_error,
                "calibration": camera.calibration.to_dict() if camera.calibration else None}


@app.post("/api/umpire/camera/connect")
def connect_camera(payload: CameraInput):
    learning.foreground()
    from threading import Event

    global camera_stop, camera_error, live_tracking
    with controls:
        if camera_stop is not None and not camera_error:
            raise ValueError("Disconnect the current camera first")
        if camera_stop is not None:
            camera_stop.set()
        camera_stop = Event()
        live_tracking = None
        camera_error = None
        camera_frames.clear()
        camera.calibration = None
        camera._still_meta = {}
        device = os.environ.get("TURF_CAMERA_STREAM") or payload.device
        Thread(target=capture_camera, args=(device, camera_stop), daemon=True).start()
    return camera_status()


@app.post("/api/umpire/camera/disconnect")
def disconnect_camera():
    global camera_stop, camera_error, live_tracking
    with controls:
        if live_tracking:
            live_tracking.stop()
            live_tracking = None
        if camera_stop is not None:
            camera_stop.set()
        camera_stop = None
        camera_error = None
        camera_frames.clear()
        camera.calibration = None
        camera._still_meta = {}
        camera._still = camera._still_jpeg = None
    return {"connected": False}


app.get("/api/umpire/camera/state")(camera_status)


@app.post("/api/umpire/camera/track")
def start_camera_tracking(payload: TrackingOptions):
    global live_tracking
    with controls:
        if live_tracking and live_tracking.active:
            raise ValueError("Live tracking is already running")
        if active_ball_tracking():
            raise ValueError("Wait for clip tracking to finish")
        if not camera_status()["fresh"] or len(camera_frames) < 5:
            raise ValueError("Wait for a steady camera feed")
        if not camera.calibration or not camera.calibration.verified or not camera.calibration.pitch:
            raise ValueError("Verify and save the pitch calibration first")
        stamps = [stamp for stamp, _ in list(camera_frames)[-60:]]
        fps = float(np.clip((len(stamps)-1)/(stamps[-1]-stamps[0]), 5, 75))
        checkpoint, profile = tracking_profile(payload.model)
        live_tracking = CameraTracking(camera.calibration.for_manual_line().to_dict(), fps,
                                       checkpoint, camera.settings.device,
                                       payload.color_mode, payload.small_ball_search,
                                       _recovery_path(payload.model, payload.small_ball_search), profile["filter"],
                                       reference_image=camera._still,flight_checkpoint=payload.flight_checkpoint())
        live_tracking.state["learning_version"] = profile["version"]
        live_tracking.state.update(payload.model_dump())
        live_tracking.start()
        return live_tracking.snapshot()


@app.post("/api/umpire/camera/stop")
def stop_camera_tracking():
    with controls:
        if live_tracking:
            live_tracking.stop()
        return {"status": "stopped"}


@app.get("/api/umpire/camera/frame.jpg")
def camera_frame():
    with controls:
        worker = live_tracking
        raw = camera_frames[-1][1] if camera_frames else None
    return jpeg((worker.preview_jpeg() if worker else None) or raw)


def recorded_interval(meta, time_s):
    fps = meta["fps"]
    if not fps or not meta["frames"] or time_s is None or time_s <= 0:
        raise ValueError("Play or seek to a timestamp after the start of the recording")
    end = min(time_s, meta["frames"] / fps)
    start = max(0, end - LOOKBACK)
    return start, end, math.ceil(start * fps - 1e-8), min(meta["frames"], math.ceil(end * fps - 1e-8))


def camera_snapshot(after_s=None):
    end = time.monotonic()
    start = end - LOOKBACK
    if (not camera_frames or camera_frames[0][0] > start
            or end - camera_frames[-1][0] >= .25):
        raise ValueError("Wait for 20 seconds of uninterrupted camera footage")
    # Retain release and rebound context across consecutive automatic jobs.
    if after_s is not None:
        start = max(start, min(after_s, end) - 3)
    frames = [(stamp, data) for stamp, data in camera_frames if start <= stamp < end]
    if not frames or any(b[0] - a[0] > .25 for a, b in zip(frames, frames[1:])):
        raise ValueError("Camera footage is interrupted. Wait for a fresh 20-second buffer.")
    return start, end, frames


def run_review(job, analysis, bounds, frames, reference, cancelled):
    started = time.perf_counter()
    review_log.info("Review %s loading YOLO checkpoint %s", job["id"], job["checkpoint"])
    timestamps = camera_jpegs = None
    if frames is not None:
        width, height = analysis.calibration.image_size
        timestamps = [stamp - job["start_s"] for stamp, _ in frames]
        camera_jpegs = [data for _, data in frames]
        fps = len(frames) / (job["end_s"] - job["start_s"])
        analysis.meta = dict(width=width, height=height, fps=fps, frames=len(frames),
                             duration_s=job["end_s"] - job["start_s"])
    if cancelled.is_set():
        return
    analysis.start(start_frame=bounds[0], end_frame=bounds[1], reference_image=reference,
                   on_demand=True, frame_times=timestamps, all_deliveries=True, cancel_event=cancelled, camera_jpegs=camera_jpegs)
    analysis._thread.join()
    if cancelled.is_set():
        return
    if analysis.error:
        raise ValueError(analysis.error)
    state = analysis.state()
    if Path(analysis.pipeline.detectors.ball.weights).resolve() != Path(job["checkpoint"]):
        raise ValueError("Loaded YOLO checkpoint does not match the requested model")
    calls = analysis.inference_calls
    if calls == 0:
        raise ValueError("No YOLO inference ran during this review")
    fps = analysis.meta["fps"]
    trajectories = {d["delivery"]: d["trajectory"] for d in analysis.pipeline.decisions}
    deliveries = []
    for item in sorted(state["deliveries"], key=lambda d: d["frame_start"]):
        trajectory = trajectories[item["delivery"]]
        start_time = trajectory[0]["time_s"]
        end_time = trajectory[-1]["time_s"]
        ball_frames = [sample for sample in trajectory
                       if sample["source"] in {"yolo", "yolo_crop"} and sample["confidence"] is not None]
        contact = item.get("bounce_frame")
        nearest = min(ball_frames, key=lambda sample: abs(sample["frame"] - contact), default=None) if contact is not None else None
        deliveries.append(dict(item, model=job["model"], checkpoint=job["checkpoint"],
                               analysis_id=job["id"], checkpoint_identity=job["checkpoint_identity"],
                               start_time_s=start_time, end_time_s=end_time,
                               trajectory=trajectory,
                               peak_yolo_detection=max(ball_frames, key=lambda sample: sample["confidence"], default=None),
                               yolo_near_contact=nearest if nearest and abs(nearest["frame"] - contact) <= 2 else None,
                               replay_start_s=max(0, start_time - 2),
                               replay_end_s=min(analysis.meta["frames"] / fps, end_time + 2)))
    review_log.info("Review %s used %s for %s YOLO calls and found %s deliveries",
                    job["id"], job["checkpoint"], calls, len(deliveries))
    latest = deliveries[-1] if deliveries else None
    with controls:
        if cancelled.is_set():
            return
        completed = dict(job, status="finished", result=latest, deliveries=deliveries,
                   inference_calls=calls, release_rejections=state.get("release_rejections", []),
                   release_diagnostics=state.get("release_diagnostics", {}),
                   seconds=round(time.perf_counter() - started, 3),
                   scanned_frames=state["scan_frames"], analysed_frames=state["dense_frames"],
                   window_frames=bounds[1] - bounds[0], fps=analysis.meta["fps"],
                   session_dir=str(analysis.session_dir))
        (analysis.session_dir / f"review_{job['id']}.json").write_text(json.dumps(completed), encoding="utf-8")
        job.update(completed)


def process_reviews():
    global review_worker
    while True:
        with controls:
            if not review_queue:
                review_worker = None
                return
            job, analysis, bounds, frames, reference, cancelled = review_queue.popleft()
            if cancelled.is_set():
                active_reviews.pop(job["id"], None)
                continue
            job["status"] = "processing"
            job["processing_started"] = time.monotonic()
        try:
            run_review(job, analysis, bounds, frames, reference, cancelled)
        except Exception as exc:
            review_log.exception("Review %s failed with YOLO checkpoint %s", job["id"], job["checkpoint"])
            with controls:
                if not cancelled.is_set():
                    job.update(status="failed", error=str(exc), deliveries=[])
        finally:
            with controls:
                if cancelled.is_set() and job["status"] != "finished":
                    job.update(status="cancelled", deliveries=[])
                active_reviews.pop(job["id"], None)


@app.post("/api/umpire/review")
def request_review(payload: Review):
    global review_worker
    with controls:
        live = payload.video_id == camera.video_id
        source = camera if live else view(payload.video_id)
        if live and payload.scope == "recording":
            raise ValueError("Full recording analysis is available for recorded video")
        if live and payload.scope == "clip":
            raise ValueError("Clip range analysis is available for recorded video")
        checkpoint = _model_path(payload.model)
        if not checkpoint.is_file():
            raise ValueError(f"YOLO {payload.model.upper()} checkpoint is missing: {checkpoint}")
        checkpoint_stat = checkpoint.stat()
        checkpoint_identity = {"size": checkpoint_stat.st_size, "modified_ns": str(checkpoint_stat.st_mtime_ns)}
        analysis = VideoAnalysis(replace(source.settings, ball_weights=str(checkpoint)))
        analysis.video_id, analysis.video_path, analysis.meta = source.video_id, source.video_path, dict(source.meta)
        cal = source.calibration
        if not cal or not cal.verified or cal.pitch is None or not cal.release_point or not cal.batsman_point:
            raise ValueError("Save a verified middle line and four pitch corners first")
        cal = cal.for_manual_line()
        analysis.calibration = cal
        frames = reference = None
        if live:
            lo, hi, frames = camera_snapshot(payload.camera_after_s)
            bounds = (0, len(frames))
            key = (payload.video_id, frames[0][0], frames[-1][0], json.dumps(cal.to_dict(), sort_keys=True))
            reference = camera._still
        else:
            if payload.scope == "recording":
                first, end = 0, source.meta["frames"]
                lo, hi = 0.0, end / source.meta["fps"]
            elif payload.scope == "clip":
                if payload.start_s is None or payload.end_s is None:
                    raise ValueError("Set both the clip start and end times")
                lo, hi = payload.start_s, clip_end_seconds(source.meta, payload.end_s)
                if hi - lo < 1.0:
                    raise ValueError("Select a clip at least 1 second long")
                first = max(0, math.floor(lo * source.meta["fps"]))
                end = min(source.meta["frames"], math.ceil(hi * source.meta["fps"]))
            else:
                lo, hi, first, end = recorded_interval(source.meta, payload.time_s)
            bounds = (first, end)
            key = (analysis.result_key(), bounds)
        key = (key, payload.model, str(checkpoint), checkpoint_stat.st_mtime_ns, payload.scope)
        if key in review_keys:
            cached = reviews[review_keys[key]]
            if cached["status"] in {"queued", "processing"} or (cached["status"] == "finished" and not payload.fresh):
                return dict(cached, reused=True)
        if bounds[0] >= bounds[1]:
            raise ValueError("No frames in the requested interval")
        if len(review_queue) >= 3:
            raise ValueError("Wait for a queued review to finish")
        review_id = uuid4().hex
        job = {"id": review_id, "video_id": payload.video_id, "start_s": lo, "end_s": hi,
               "prediction_mode": "binary",
               "bounce_engine": analysis.settings.bounce_engine,
               "line_convention": analysis.calibration.line_convention,
               "decision_policy": "first_contact_only",
               "live": live, "model": payload.model, "checkpoint": str(checkpoint), "scope": payload.scope, "checkpoint_identity": checkpoint_identity,
               "status": "queued", "interval": list(bounds), "requested_at_unix": time.time()}
        if live and payload.camera_after_s is not None:
            job["camera_coverage_gap_s"] = round(max(0, lo - payload.camera_after_s), 3)
        reviews[review_id] = job
        review_keys[key] = review_id
        cancelled = Event()
        active_reviews[review_id] = (analysis, cancelled)
        review_queue.append((job, analysis, bounds, frames, reference, cancelled))
        if review_worker is None:
            review_worker = Thread(target=process_reviews, daemon=True)
            review_worker.start()
        return dict(job)


@app.get("/api/umpire/saved-review")
def latest_recording_review(video_id: str, model: ModelName = "y26"):
    resolve_video(UMPIRE.settings, video_id)
    recent_window = None
    for path in sorted(Path("sessions").glob("turf_analysis_*/review_*.json"), reverse=True):
        result = json.loads(path.read_text(encoding="utf-8"))
        if (result.get("video_id") == video_id and result.get("model") == model
                and result.get("status") == "finished" and not result.get("live")
                and result.get("decision_policy") == "first_contact_only"):
            if result.get("scope") == "recording":
                return with_decision_modes(result)
            if recent_window is None:
                recent_window = result
    return with_decision_modes(recent_window) if recent_window else None


@app.get("/api/umpire/review/{review_id}")
def review_status(review_id: str):
    with controls:
        if review_id in reviews:
            job = dict(reviews[review_id])
            if job["status"] in {"queued", "processing", "cancelling"}:
                analysis, _ = active_reviews[review_id]
                start, end = job["interval"]
                job["processed_frames"] = analysis.frames_processed
                job["total_frames"] = end - start
                job["elapsed_s"] = round(time.monotonic() - job["processing_started"], 1) if "processing_started" in job else 0
                job["deliveries_found"] = len(analysis.pipeline.decisions) if analysis.pipeline else 0
                if analysis.pipeline:
                    job["release_diagnostics"] = dict(analysis.pipeline.release_diagnostics)
            return with_decision_modes(job)
        if len(review_id) == 32 and all(c in "0123456789abcdef" for c in review_id):
            saved = next(Path("sessions").glob(f"turf_analysis_*/review_{review_id}.json"), None)
            if saved is not None:
                result = json.loads(saved.read_text(encoding="utf-8"))
                if result.get("decision_policy") != "first_contact_only":
                    result["prediction_mode"] = "historical"
                return with_decision_modes(result)
        raise HTTPException(404, "Review not found")


@app.post("/api/umpire/review/{review_id}/cancel")
def cancel_review(review_id: str):
    with controls:
        job = reviews.get(review_id)
        if job is None:
            raise HTTPException(404, "Review not found")
        if job["status"] in {"queued", "processing"}:
            _, cancelled = active_reviews[review_id]
            cancelled.set()
            if job["status"] == "queued":
                for entry in review_queue:
                    if entry[0]["id"] == review_id:
                        review_queue.remove(entry)
                        break
                active_reviews.pop(review_id)
                job.update(status="cancelled", deliveries=[])
            else:
                job["status"] = "cancelling"
        return review_status(review_id)


def delivery_evidence(job, result, kind):
    if kind not in {"trail", "strip", "bounce", "candidate", "last_detection"} or kind not in result.get("evidence", ()):
        raise HTTPException(404, "Evidence not found")
    return FileResponse(Path(job["session_dir"]) / f"delivery_{result['delivery']}_{kind}.jpg",
                        media_type="image/jpeg")


@app.get("/api/umpire/review/{review_id}/delivery/{delivery}/evidence/{kind}")
def review_delivery_evidence(review_id: str, delivery: int, kind: str):
    job = review_status(review_id)
    result = next((d for d in job.get("deliveries", []) if d["delivery"] == delivery), {})
    return delivery_evidence(job, result, kind)


@lru_cache(maxsize=24)
def bounce_frame_sequence(path, modified, pivot, point):
    """Decode consecutive source ordinals once and cache only the small crops."""
    cap = cv2.VideoCapture(str(path))
    frames = {}
    try:
        start = max(0, pivot - 3)
        if not cap.isOpened():
            return frames
        _advance_source_frames(cap, 0, start)
        for index in range(start, pivot + 4):
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            size = min(w, h, max(150, round(w * .18)))
            x = max(0, min(w - size, round(point[0] - size / 2)))
            y = max(0, min(h - size, round(point[1] - size / 2)))
            ok, encoded = cv2.imencode(".jpg", frame[y:y+size, x:x+size],
                                       [cv2.IMWRITE_JPEG_QUALITY, 94])
            if ok:
                frames[index] = (encoded.tobytes(), x, y, size)
    finally:
        cap.release()
    return frames


@app.get("/api/umpire/review/{review_id}/delivery/{delivery}/bounce-frame/{index}")
def review_bounce_frame(review_id: str, delivery: int, index: int,
                        mode: Literal["prototype", "strict"] = "prototype"):
    job = review_status(review_id)
    row = next((d for d in job.get("deliveries", []) if d["delivery"] == delivery), None)
    if job.get("live") or not row:
        raise HTTPException(404, "Source frame unavailable")
    contact = row.get("prototype_prediction", {}) if mode == "prototype" else {}
    candidate = row.get("candidate") or {}
    pivot = contact.get("bounce_frame", row.get("bounce_frame"))
    point = contact.get("bounce_point", row.get("bounce_point"))
    if point is None:
        pivot, point = candidate.get("frame"), candidate.get("point")
    if point is None or pivot is None or index < 0 or abs(index - pivot) > 3:
        raise HTTPException(404, "Source frame unavailable")
    path = resolve_video(UMPIRE.settings, job["video_id"])
    try:
        crop = bounce_frame_sequence(path, path.stat().st_mtime_ns, pivot, tuple(point)).get(index)
    except ValueError:
        crop = None
    if crop is None:
        raise HTTPException(404, "Source frame unavailable")
    data, x, y, size = crop
    return Response(data, media_type="image/jpeg", headers={"X-Crop-Origin": f"{x},{y},{size}"})


@app.get("/api/umpire/review/{review_id}/evidence/{kind}")
def review_evidence(review_id: str, kind: str):
    job = review_status(review_id)
    return delivery_evidence(job, job.get("result") or {}, kind)


@app.get("/api/umpire/calibration/still.jpg")
def calibration_frame(video_id: str, reference_frame: int | None = None, frame_key: str | None = None):
    with controls:
        analysis = camera if video_id == camera.video_id else view(video_id)
        if reference_frame is not None or frame_key is not None:
            if reference_frame is None or frame_key is None:
                raise ValueError("Incomplete calibration frame reference.")
            analysis.restore_still(reference_frame, frame_key)
        return jpeg(analysis.still_jpeg())


@app.get("/api/umpire/frame.jpg")
def current_frame(video_id: str):
    return jpeg(view(video_id).latest_jpeg())


@app.get("/api/umpire/evidence")
def evidence(video_id: str, delivery: int, kind: str = "trail"):
    analysis = view(video_id)
    image = analysis.evidence(delivery, kind)
    if image is not None:
        return jpeg(image)
    if kind in {"trail", "strip", "bounce", "candidate", "last_detection"}:
        path, _ = saved_result(video_id, analysis.result_key())
        if path:
            file = path.parent / f"delivery_{delivery}_{kind}.jpg"
            if file.is_file():
                return FileResponse(file, media_type="image/jpeg")
    raise HTTPException(404, "No evidence frame available")


def learning_busy():
    with controls:
        return bool(camera_stop is not None or active or pending or active_reviews or review_queue
                    or active_ball_tracking() or annotation_store.training_active())


learning = LearningWorker(learning_busy, lambda: available_tracking_models()["adaptive"])
app.router.add_event_handler("startup", learning.start)
app.router.add_event_handler("shutdown", learning.close)


@app.get("/api/umpire/learning")
def learning_status():
    return learning.status()
