"""Recorded-video analysis session for the turf dashboard.

The operator picks (or uploads) a video, calibrates the single middle line on
one frame, and starts the analysis.  Frames are read sequentially from the
file, processed in memory and immediately discarded - nothing per frame is
written to disk.  The only files created are the small evidence JPEGs of a
delivery and the session's ``decisions.json``.

``LiveUmpire`` is kept as an alias for older imports.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
import json
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional
from uuid import uuid4

import cv2
import numpy as np

from .activity import ReleaseArea, scan_windows
from .annotation_store import source_key
from .detector import Detectors
from .midline import MiddleLineCalibration, calibration_from_click
from .pipeline import UmpirePipeline, encode_jpeg
from .settings import UmpireSettings
from .video_frames import advance_source_frames as _advance_source_frames, source_frame_count

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}
UPLOAD_DIR = Path("sessions") / "videos"


@lru_cache(maxsize=1)
def _analysis_detector(weights, modified, imgsz, conf, device):
    return Detectors(weights, "", imgsz, conf, device=device, with_person=False)


# ------------------------------------------------------------------- library
def _safe_upload_name(name: str) -> str:
    stem = Path(name).stem
    suffix = Path(name).suffix.lower() or ".mp4"
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._") or "video"
    return f"{stem}{suffix}"


def list_videos(settings: UmpireSettings) -> list[dict]:
    """Every video the operator can pick, with its basic metadata."""
    items: list[dict] = []
    seen: set[str] = set()
    roots = [Path(p.strip()) for p in str(settings.video_dirs).split(",") if p.strip()]
    for root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.glob("*")):
            if not path.is_file() or path.suffix.lower() not in VIDEO_EXTS:
                continue
            rel = path.as_posix()
            if rel in seen:
                continue
            seen.add(rel)
            items.append(_video_entry(rel, path))
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    for path in sorted(UPLOAD_DIR.glob("*")):
        if path.suffix.lower() in VIDEO_EXTS and path.is_file():
            vid = f"upload:{path.name}"
            if vid in seen:
                continue
            seen.add(vid)
            entry = _video_entry(vid, path)
            entry["uploaded"] = True
            items.append(entry)
    items.sort(key=lambda v: (v.get("uploaded", False), v["name"].lower()))
    return items


def _video_entry(video_id: str, path: Path, *, verify=False) -> dict:
    meta = video_meta(path, verify=verify)
    return {
        "id": video_id,
        "name": path.name,
        "path": str(path),
        "size_mb": round(path.stat().st_size / (1024 * 1024), 1),
        **meta,
    }


def resolve_video(settings: UmpireSettings, video_id: str) -> Path:
    """Map a video id back to a file, refusing anything outside the library."""
    text = str(video_id or "").strip()
    if not text:
        raise ValueError("no video selected")
    roots = [Path(p.strip()) for p in str(settings.video_dirs).split(",") if p.strip()]
    if text.startswith("upload:"):
        roots = [UPLOAD_DIR]
        text = text.removeprefix("upload:")
    for root in roots:
        for path in root.glob("*"):
            expected = path.name if root == UPLOAD_DIR else path.as_posix()
            if (text == expected and path.suffix.lower() in VIDEO_EXTS and path.is_file()
                    and path.resolve().parent == root.resolve()):
                return path.resolve()
    raise ValueError("Select a recorded video from the library.")


def video_meta(path: Path, *, verify=True) -> dict:
    path = path.resolve()
    stat = path.stat()
    meta = _video_meta(path, stat.st_mtime_ns, stat.st_size)
    if verify and meta["fps"] > 0:
        frames = source_frame_count(path, meta["frames"])
        if frames is not None and frames != meta["frames"]:
            return {**meta, "reported_frames": meta["frames"], "frames": frames,
                    "duration_s": round(frames / meta["fps"], 1)}
    return meta


@lru_cache(maxsize=64)
def _video_meta(path: Path, mtime_ns: int, size: int) -> dict:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return {"fps": 0.0, "frames": 0, "width": 0, "height": 0, "duration_s": 0.0}
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return {
            "codec": int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode("ascii", errors="replace"),
            "fps": fps,
            "frames": frames,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
            "duration_s": round(frames / fps, 1) if fps else 0.0,
        }
    finally:
        cap.release()


playback_lock = threading.Lock()


def browser_video(path: Path) -> Path:
    """Provide a seekable browser copy when the source codec needs conversion."""
    codec = video_meta(path, verify=False).get("codec", "").lower()
    if path.suffix.lower() in {".mp4", ".m4v"} and codec in {"h264", "avc1"}:
        return path
    if path.suffix.lower() == ".webm" and codec in {"vp80", "vp90", "av01"}:
        return path

    import imageio_ffmpeg

    stat = path.stat()
    identity = f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    key = hashlib.sha256(identity.encode()).hexdigest()[:20]
    target = UPLOAD_DIR.parent / f"playback_{key}.mp4"
    with playback_lock:
        if not target.exists():
            temporary = target.with_suffix(".tmp.mp4")
            try:
                subprocess.run([
                    imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-y",
                    "-i", str(path), "-map", "0:v:0", "-map", "0:a:0?",
                    "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "ultrafast",
                    "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-c:a", "aac", "-movflags", "+faststart", str(temporary),
                ], check=True, capture_output=True, timeout=600)
                temporary.replace(target)
            except (OSError, subprocess.SubprocessError) as exc:
                raise ValueError("This recording could not be converted for browser playback") from exc
            finally:
                temporary.unlink(missing_ok=True)
    return target


def calibration_path_for(settings: UmpireSettings, video_id: str) -> Path:
    digest = hashlib.sha1(str(video_id).encode("utf-8")).hexdigest()[:8]
    stem = Path(video_id.split(":", 1)[-1]).stem
    stem = re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_") or "video"
    return Path(settings.calibration_dir) / f"midline_{stem}_{digest}.json"


# ------------------------------------------------------------------ analysis
class VideoAnalysis:
    """Owns the source video, the worker thread and the dashboard state."""

    def __init__(self, settings: Optional[UmpireSettings] = None) -> None:
        self.settings = settings or UmpireSettings.load()
        self.calibration: Optional[MiddleLineCalibration] = None
        self.video_id: str = ""
        self.video_path: Optional[Path] = None
        self.pipeline: Optional[UmpirePipeline] = None
        self.session_dir: Optional[Path] = None
        self.error: Optional[str] = None
        self.realtime = False

        self.meta: dict = {"fps": 0.0, "frames": 0, "width": 0, "height": 0, "duration_s": 0.0}
        self.frames_processed = 0
        self.current_frame = 0
        self.start_frame = 0
        self.end_frame: Optional[int] = None

        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._paused = False
        self._jpeg: Optional[bytes] = None
        self._seq = 0
        self._cond = threading.Condition()
        self._still: Optional[object] = None
        self._still_jpeg: Optional[bytes] = None
        self._still_meta: dict = {}
        self._saved_decisions = 0
        self._started_at: Optional[str] = None

    # --------------------------------------------------------------- lifecycle
    @property
    def running(self) -> bool:
        return self._running

    @property
    def paused(self) -> bool:
        return self._paused

    def select_video(self, video_id: str, *, verify=True) -> dict:
        """Make a video the active one and load its saved calibration, if any."""
        if self._running:
            raise ValueError("stop the analysis before switching videos")
        path = resolve_video(self.settings, video_id)
        self.video_id = str(video_id)
        self.video_path = path
        self.meta = video_meta(path, verify=verify)
        self.frames_processed = 0
        self.current_frame = 0
        self._still = None
        self._still_jpeg = None
        self._still_meta = {}
        self._jpeg = None
        self.pipeline = None
        self.session_dir = None
        self.error = None
        self.calibration = None
        for candidate in (calibration_path_for(self.settings, self.video_id),):
            if candidate.exists():
                try:
                    saved = MiddleLineCalibration.load(candidate)
                    if (saved.video == video_id and saved.image_size == [self.meta["width"], self.meta["height"]]
                            and (not saved.source_sha256 or saved.source_sha256 == source_key(path))):
                        self.calibration = saved
                    break
                except Exception as exc:
                    print(f"[umpire] calibration could not be read ({candidate}): {exc}")
        return self.state()

    def ensure_video(self) -> Path:
        if self.video_path is None:
            videos = list_videos(self.settings)
            if not videos:
                raise ValueError("no videos available: upload one first")
            self.select_video(videos[0]["id"])
        assert self.video_path is not None
        return self.video_path

    def result_key(self):
        if self.calibration is None or self.video_path is None:
            return None
        def file_stamp(path):
            info = Path(path).stat()
            return (info.st_size, info.st_mtime_ns)
        calibration = self.calibration.to_dict()
        calibration.pop("created_at", None)
        try:
            weights_stamp = file_stamp(self.settings.ball_weights)
        except FileNotFoundError:
            weights_stamp = None
        identity = [self.video_id, file_stamp(self.video_path), weights_stamp,
                    calibration, vars(self.settings), "detector-first-v30-pitch-contact"]
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def start(self, video_id: Optional[str] = None, realtime: bool = False,
              start_frame: int = 0, end_frame: Optional[int] = None,
              reference_image=None, on_demand: bool = False, frame_times=None,
              all_deliveries: bool = False, cancel_event=None, camera_jpegs=None) -> dict:
        if self._running:
            raise ValueError("the analysis is already running")
        if video_id and video_id != self.video_id:
            self.select_video(video_id)
        path = self.ensure_video() if camera_jpegs is None else None
        if camera_jpegs is not None and (not all_deliveries or reference_image is None
                                         or frame_times is None or len(frame_times) != len(camera_jpegs)):
            raise ValueError("Camera analysis requires a calibrated reference and an uninterrupted snapshot")
        if self.calibration is None:
            raise ValueError("calibrate the middle line before starting the analysis")

        if not 0 <= start_frame < (end_frame or self.meta["frames"]) <= self.meta["frames"]:
            raise ValueError("Invalid analysis interval")
        checkpoint = Path(self.settings.ball_weights)
        if not checkpoint.is_file():
            raise ValueError(f"Ball detector checkpoint is missing: {checkpoint.resolve()}")
        if reference_image is None:
            self.capture_still(self.video_id, self.calibration.reference_frame)
        else:
            self._still = reference_image
        self.error = None
        self._result_key = self.result_key()
        self.scan_frames = self.dense_frames = 0
        self._jpeg = None
        self.pipeline = UmpirePipeline(
            self.calibration,
            self.settings,
            fps=float(self.meta.get("fps") or 60.0),
            reference_image=self._still,
            detectors=_analysis_detector(self.settings.ball_weights, Path(self.settings.ball_weights).stat().st_mtime_ns,
                                         self.settings.ball_imgsz, self.settings.ball_conf, self.settings.device),
            log=lambda message: print(f"[umpire] {message}"),
        )
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.session_dir = Path("sessions") / f"turf_analysis_{stamp}"
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.calibration.save(self.session_dir / "calibration.json")

        self.realtime = bool(realtime)
        self._on_demand = on_demand
        self._all_deliveries = all_deliveries
        self._cancel_event = cancel_event
        self.inference_calls = 0
        self._review_frame_times = frame_times
        self.start_frame = max(0, int(start_frame or 0))
        inner_end = end_frame
        self.end_frame = int(inner_end) if inner_end else int(self.meta.get("frames") or 0) or None
        self.frames_processed = 0
        self.current_frame = self.start_frame
        self._saved_decisions = 0
        self._started_at = datetime.now().isoformat(timespec="seconds")
        self._paused = False
        self._running = True
        self._thread = threading.Thread(target=self._loop, args=(path, camera_jpegs), daemon=True)
        self._thread.start()
        return self.state()

    def _loop(self, path: Optional[Path], camera_jpegs=None) -> None:
        cap = cv2.VideoCapture(str(path)) if camera_jpegs is None else None
        detector = self.pipeline.detectors.ball
        initial_calls = detector.calls
        try:
            if cap is not None and not cap.isOpened():
                raise ValueError(f"cannot open video: {path}")
            fps = float(self.meta.get("fps") or 0.0)
            begun = time.time()
            if self._all_deliveries:
                windows = ((self.start_frame, self.end_frame),)
            else:
                windows, self.scan_frames = scan_windows(path, self.calibration, self.start_frame, self.end_frame, fps)
            if not self._all_deliveries and self._on_demand and ReleaseArea(self.calibration, self.meta["width"], self.meta["height"]).derived:
                tail = max(self.start_frame, self.end_frame - round(3 * fps))
                # Outside activity-selected windows the tracker still probes full frames
                # periodically. Keep the original timeline available to it.
                windows = ((tail, self.end_frame),)
                if tail > self.start_frame:
                    windows += ((self.start_frame, self.end_frame),)
            elif not self._all_deliveries and self._on_demand:
                tail = max(self.start_frame, self.end_frame - round(2 * fps))
                tail_windows = ((tail, self.end_frame),)
                if tail > self.start_frame:
                    # A stationary proposal on the first frame can delay acquisition.
                    tail_windows += ((tail + 1, self.end_frame),)
                windows = tail_windows + tuple(
                    (lo, hi) for lo, hi in reversed(windows) if lo < tail)
                if not any(lo == self.start_frame and hi == self.end_frame for lo, hi in windows):
                    windows += ((self.start_frame, self.end_frame),)
            self.dense_frames = 0
            next_frame = 0
            def stopped():
                return not self._running or (self._cancel_event is not None and self._cancel_event.is_set())

            for lo, hi in windows:
                if not self._running:
                    break
                if self._on_demand:
                    self.pipeline.rearm_at = 0
                if cap is not None and lo < next_frame:
                    cap.release()
                    cap = cv2.VideoCapture(str(path))
                    next_frame = 0
                if cap is not None and not _advance_source_frames(cap, next_frame, lo, stopped):
                    break
                next_frame = lo
                self.pipeline.begin_window()
                for index in range(lo, hi):
                    while self._running and self._paused:
                        time.sleep(0.05)
                    if not self._running or (self._cancel_event is not None and self._cancel_event.is_set()):
                        break
                    if cap is None:
                        frame = cv2.imdecode(np.frombuffer(camera_jpegs[index], np.uint8), cv2.IMREAD_COLOR)
                        if frame is None or list(frame.shape[1::-1]) != self.calibration.image_size:
                            raise ValueError("Camera snapshot contains an invalid frame or changed resolution")
                    else:
                        ok, frame = cap.read()
                        if not ok:
                            raise ValueError(f"Video decoding ended early at frame {index}")
                    next_frame = index + 1
                    self.current_frame = index
                    timestamp = (self._review_frame_times[index] if self._review_frame_times is not None
                                 else cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
                    annotated = self.pipeline.process(frame, index, timestamp, render_preview=not self._on_demand)
                    self.dense_frames += 1
                    self.frames_processed = index + 1 - self.start_frame
                    if not self._on_demand and index % max(1, round(fps/8)) == 0:
                        jpeg = encode_jpeg(self._resize(annotated), self.settings.jpeg_quality)
                        with self._cond:
                            self._jpeg = jpeg
                            self._seq += 1
                            self._cond.notify_all()
                    if len(self.pipeline.decisions) != self._saved_decisions:
                        self._save_decisions()
                    if self.realtime:
                        time.sleep(max(0, min(.25, begun + self.dense_frames/fps-time.time())))
                if self._cancel_event is not None and self._cancel_event.is_set():
                    break
                self.pipeline.finalize()
                if self._on_demand and not self._all_deliveries and self.pipeline.decisions:
                    break
            if self._running and not (self._cancel_event is not None and self._cancel_event.is_set()):
                self.current_frame = self.end_frame - 1
                self.frames_processed = self.end_frame - self.start_frame
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            print(f"[umpire] analysis stopped: {self.error}")
        finally:
            if cap is not None:
                cap.release()
            if self.pipeline is not None and not (self._cancel_event is not None and self._cancel_event.is_set()):
                try:
                    self.pipeline.finalize()
                    self._save_decisions()
                    self._publish_frame()
                except Exception as exc:
                    self.error = f"{type(exc).__name__}: {exc}"
            self.inference_calls = detector.calls - initial_calls
            self._running = False

    def _publish_frame(self) -> None:
        if self.pipeline is None:
            return
        frame = self.pipeline.latest_image()
        jpeg = encode_jpeg(self._resize(frame), self.settings.jpeg_quality) if frame is not None else None
        with self._cond:
            self._jpeg = jpeg or self._jpeg
            self._seq += 1
            self._cond.notify_all()

    def pause(self) -> dict:
        if not self._running:
            raise ValueError("nothing is running")
        self._paused = True
        return self.state()

    def resume(self) -> dict:
        if not self._running:
            raise ValueError("nothing is running")
        self._paused = False
        return self.state()

    def stop(self) -> dict:
        self._running = False
        self._paused = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=4.0)
        self._thread = None
        return self.state()

    def _resize(self, frame):
        width = int(self.settings.stream_width)
        if width and frame is not None and frame.shape[1] > width:
            scale = width / frame.shape[1]
            return cv2.resize(frame, (width, int(round(frame.shape[0] * scale))),
                              interpolation=cv2.INTER_AREA)
        return frame

    # ------------------------------------------------------------------ video
    def upload(self, filename: str, stream) -> dict:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        name = _safe_upload_name(filename)
        if Path(name).suffix not in VIDEO_EXTS:
            raise ValueError("Unsupported video format")
        target = UPLOAD_DIR / name
        stem, suffix = target.stem, target.suffix
        counter = 1
        while target.exists():
            target = UPLOAD_DIR / f"{stem}_{counter}{suffix}"
            counter += 1
        with target.open("xb") as dest:
            shutil.copyfileobj(stream, dest)
        meta = video_meta(target)
        if not meta.get("frames"):
            target.unlink(missing_ok=True)
            raise ValueError("that file could not be read as a video")
        return _video_entry(f"upload:{target.name}", target, verify=True)

    def _frame_key(self, frame: int) -> str:
        """Identify a frame across restarts without keeping the video in memory."""
        stamp = self.video_path.stat()
        identity = [self.video_id, str(self.video_path), stamp.st_size, stamp.st_mtime_ns, frame]
        return hashlib.sha256(json.dumps(identity).encode()).hexdigest()

    def restore_still(self, frame: int, key: str) -> None:
        """Use the frame shown in this tab, even after a restart or another capture."""
        if (self.video_path is None or frame < 0 or key != self._frame_key(frame)):
            raise ValueError("The recording or reference frame changed. Capture a new frame and check the pitch markings.")
        if self._still_meta.get("frame_key") != key or self._still_jpeg is None:
            self.capture_still(self.video_id, frame=frame)
        if self._still_meta.get("frame_key") != key:
            raise ValueError("The recording changed while reading it. Capture a new frame.")

    def capture_still(self, video_id: Optional[str], frame: int = 0,
                      time_s: Optional[float] = None) -> dict:
        if self._running:
            raise ValueError("stop the analysis before capturing a calibration frame")
        if video_id and video_id != self.video_id:
            self.select_video(video_id)
        path = self.ensure_video()
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise ValueError(f"cannot open video: {path}")
            fps = float(self.meta.get("fps") or 0.0)
            target = int(round(time_s * fps)) if time_s is not None else int(frame or 0)
            target = max(0, target)
            if time_s is not None and self.meta.get("frames"):
                target = min(target, self.meta["frames"]-1)
            key = self._frame_key(target)
            _advance_source_frames(cap, 0, target)
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"cannot read frame {target} from {path.name}")
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        finally:
            cap.release()
        self._still = image
        self._still_jpeg = encode_jpeg(image, 92)
        self._still_meta = {
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
            "frame": target,
            "frame_key": key,
            "time_s": round(timestamp, 3),
            "video_id": self.video_id,
        }
        return {**self._still_meta, "fps": round(fps, 2)}

    def still_jpeg(self) -> Optional[bytes]:
        return self._still_jpeg

    def still_meta(self) -> dict:
        return self._still_meta

    def latest_jpeg(self) -> Optional[bytes]:
        with self._cond:
            if self._jpeg is not None:
                return self._jpeg
        return self._still_jpeg

    def wait_for_frame(self, last_seq: int, timeout: float = 2.0) -> tuple[int, Optional[bytes]]:
        with self._cond:
            self._cond.wait_for(lambda: self._seq != last_seq, timeout=timeout)
            return self._seq, self._jpeg

    # ------------------------------------------------------------- calibration
    def set_calibration(self, payload: dict) -> dict:
        if self._running:
            raise ValueError("stop the analysis before changing the calibration")
        video_id = payload.get("video_id") or self.video_id
        if not self.video_id or video_id != self.video_id:
            raise ValueError("Select the recording that matches the calibration frame.")
        frame, key = payload.get("reference_frame"), payload.get("frame_key")
        if frame is not None or key is not None:
            if frame is None or key is None:
                raise ValueError("Incomplete frame reference. Capture a new frame.")
            self.restore_still(frame, key)
        if self._still_meta.get("video_id") != video_id:
            raise ValueError("No calibration frame is available. Capture a fresh frame in Step 3.")
        if self.calibration and self.calibration.venue_line_confirmed and not payload.get("venue_line_confirmed"):
            raise ValueError("Refresh Studio and mark both ends of the no-ball line before replacing your saved line.")
        size = [self.meta["width"], self.meta["height"]]
        if self.video_path is not None and [self._still_meta["width"], self._still_meta["height"]] != size:
            raise ValueError("The frame size changed. Reopen the recording before calibration.")
        corners = payload["pitch"]
        visible_points = payload["line"] if payload.get("pitch_complete") else [*payload["line"], *corners]
        visible_points = [*visible_points, *(p for p in (payload.get("release_point"), payload.get("batsman_point")) if p is not None)]
        for x, y in visible_points:
            if not (0 <= x < size[0] and 0 <= y < size[1]):
                raise ValueError("Calibration points must lie inside the image")
        bowler_end = [(a + b) / 2 for a, b in zip(corners[0], corners[1])]
        batting_end = [(a + b) / 2 for a, b in zip(corners[2], corners[3])]
        cal = calibration_from_click(dict(payload, image_size=size, reference_frame=self._still_meta["frame"],
                                          bowler_reference=bowler_end,
                                          release_point=payload.get("release_point") or bowler_end,
                                          batsman_point=payload.get("batsman_point") or batting_end), video=video_id)
        if cal.length_px < 12:
            raise ValueError("Mark both ends of the painted middle line")
        if [cal.side_of(p) for p in corners] != ["bowler", "bowler", "batsman", "batsman"]:
            raise ValueError("Start with the two corners at the bowler's end, then follow the pitch perimeter")
        if cal.side_of(cal.release_point) != "bowler" or cal.side_of(cal.batsman_point) != "batsman":
            raise ValueError("Mark release and batting positions on their respective sides")
        if cal.venue_line_confirmed:
            cal = cal.for_manual_line()
            if self.video_path is not None:
                cal.source_sha256 = source_key(self.video_path)
                cal.line_revision = uuid4().hex
        cal.save(calibration_path_for(self.settings, video_id))
        self._jpeg = None
        self.frames_processed = 0
        self.calibration = cal
        self.pipeline = None
        self.session_dir = None
        return cal.to_dict()

    # -------------------------------------------------------------- decisions
    def _save_decisions(self) -> None:
        if self.pipeline is None or self.session_dir is None:
            return
        payload = {
            "session": self.session_dir.name,
            "prediction_format": "release-v3",
            "result_key": self._result_key,
            "interval": [self.start_frame, self.end_frame],
            "scan_frames": getattr(self,"scan_frames",0),
            "dense_frames": getattr(self,"dense_frames",0),
            "error": self.error,
            "progress": min(1, self.frames_processed / max(1, (self.end_frame or self.meta["frames"]) - self.start_frame)),
            "rule": "underarm_turf_first_bounce",
            "video": self.video_id,
            "started_at": self._started_at,
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "frames_processed": self.frames_processed,
            "calibration": self.calibration.to_dict() if self.calibration else None,
            "release_diagnostics": self.pipeline.release_diagnostics,
            "deliveries": self.pipeline.decisions,
        }
        for d in self.pipeline.decisions[self._saved_decisions:]:
            for kind, jpeg in self.pipeline.decision_images[d["delivery"]].items():
                (self.session_dir / f"delivery_{d['delivery']}_{kind}.jpg").write_bytes(jpeg)
        temporary = self.session_dir / "decisions.tmp"
        temporary.write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        temporary.replace(self.session_dir / "decisions.json")
        self._saved_decisions = len(self.pipeline.decisions)

    def confirm(self, delivery: int, outcome: str, note: str = "") -> dict:
        if self.pipeline is None:
            raise ValueError("no deliveries yet")
        if outcome not in ("LEGAL", "NO_BALL", "REVIEW"):
            raise ValueError(f"invalid umpire outcome: {outcome}")
        for decision in self.pipeline.decisions:
            if decision["delivery"] == delivery:
                decision["confirmed_outcome"] = outcome
                decision["needs_confirmation"] = False
                decision["umpire_confirmation"] = {
                    "outcome": outcome,
                    "note": note,
                    "at": datetime.now().isoformat(timespec="seconds"),
                }
                self._save_decisions()
                return self.pipeline._public_state(decision)
        raise ValueError(f"delivery {delivery} not found")

    def evidence(self, delivery: int, kind: str) -> Optional[bytes]:
        if self.pipeline is None:
            return None
        return self.pipeline.decision_images.get(int(delivery), {}).get(kind)

    # -------------------------------------------------------------------- state
    def state(self) -> dict:
        pipeline_state = self.pipeline.state() if self.pipeline is not None else {
            "frames": self.current_frame, "processing_fps": 0.0, "tracking": False,
            "track_points": 0, "ball": None, "deliveries": [], "delivery_count": 0,
        }
        total = int(self.meta.get("frames") or 0)
        progress = self.frames_processed / max(1, (self.end_frame or total) - self.start_frame)
        return {
            "running": self._running,
            "paused": self._paused,
            "realtime": self.realtime,
            "video_id": self.video_id,
            "video_name": self.video_path.name if self.video_path else None,
            "video_meta": self.meta,
            "total_frames": total,
            "interval": [self.start_frame, self.end_frame or total],
            "current_frame": self.current_frame,
            "current_time_s": round(self.current_frame / self.meta["fps"], 2)
            if self.meta.get("fps") else None,
            "progress": round(min(1.0, max(0.0, progress)), 4),
            "frames_processed": self.frames_processed,
            "dense_frames": getattr(self,"dense_frames",0),
            "scan_frames": getattr(self,"scan_frames",0),
            "error": self.error,
            "session_dir": str(self.session_dir) if self.session_dir else None,
            "calibration": self.calibration.to_dict() if self.calibration else None,
            "has_calibration": self.calibration is not None,
            "calibration_path": str(calibration_path_for(self.settings, self.video_id))
            if self.video_id else None,
            "still": self._still_meta,
            **pipeline_state,
        }


# Backwards-compatible name for older imports.
LiveUmpire = VideoAnalysis
