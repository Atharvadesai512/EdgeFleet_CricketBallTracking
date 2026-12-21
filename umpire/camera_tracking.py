"""One-slot live inference queue. Capture never waits for a prediction."""
from collections import deque
from pathlib import Path
from threading import Condition, Thread
import time

import cv2
import numpy as np

from .ball_search import AdaptiveBallSearch
from .ball_tracking import (BallCandidateTracker, _draw_trail, draw_visual_position, measure_frame,
                            tracking_detector, recovery_detector)
from .bounce_review import draw_bounce_marker
from .flight_net import load_candidate
from .online_bounce import OnlineBounce
from .pitch_alignment import PitchAlignment,marker_at_view


class CameraTracking:
    def __init__(self, calibration, fps, checkpoint, device, color_mode, focused, recovery_checkpoint=None,
                 review_filter=None, reference_image=None, flight_checkpoint=None):
        self.flight_checkpoint=flight_checkpoint
        self.alignment = PitchAlignment(reference_image, calibration) if reference_image is not None else None
        self.review_filter = review_filter
        self.calibration = calibration
        self.fps = fps
        self.checkpoint = Path(checkpoint).resolve()
        self.device = device
        self.color_mode = color_mode
        self.focused = focused
        self.recovery_checkpoint = recovery_checkpoint
        self.condition = Condition()
        self.pending = None
        self.preview = None
        self.index = 0
        self.active = True
        self.state = dict(status="warming", processed=0, dropped=0, warmup_skipped=0, fps=0,
                          contact=None, lost=None)

    def start(self):
        Thread(target=self._run, daemon=True).start()

    def stop(self, error=None):
        with self.condition:
            self.active = False
            self.pending = None
            self.preview = None
            self.state.update(status="failed" if error else "stopped", error=error, contact=None, lost=None)
            self.condition.notify_all()

    def snapshot(self):
        with self.condition:
            return dict(self.state)

    def preview_jpeg(self):
        """Render only when requested. Never draw a stale box on a newer frame."""
        with self.condition:
            preview = self.preview
            contact = self.state["contact"]
        if preview is None:
            return None
        frame, index, trail, detection, visual, stamp, view = preview
        if time.monotonic() - stamp > .25:
            return None
        image = frame.copy()
        if self.alignment:
            self.alignment.draw(image,view)
        _draw_trail(image, trail, index, self.fps)
        if detection:
            center = tuple(np.rint(detection.center).astype(int))
            radius = round(max(detection.width, detection.height) / 2) + 4
            cv2.circle(image, center, radius, (35, 65, 255), 2, cv2.LINE_AA)
        elif visual:
            draw_visual_position(image, visual)
        if contact and 0 <= index-contact["frame"] < self.fps*1.5:
            marker=marker_at_view(contact,view)
            if marker:
                draw_bounce_marker(image,marker,label=False)
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])
        return encoded.tobytes() if ok else None

    def submit(self, stamp, frame):
        with self.condition:
            if not self.active:
                return
            if self.pending is not None:
                key = "warmup_skipped" if self.state["status"] == "warming" else "dropped"
                self.state[key] += 1
            self.pending = (self.index, stamp, frame)
            self.index += 1
            self.condition.notify()

    def _run(self):
        try:
            detector = tracking_detector(self.checkpoint, self.checkpoint.stat().st_mtime_ns,
                                         960, .10, self.device, live=True)
            width, height = self.calibration["image_size"]
            flight_net=load_candidate(self.flight_checkpoint,self.device,(width,height))
            detector.detect(np.zeros((height, width, 3), np.uint8))
            recovery = None
            if self.focused:
                detector.detect(np.zeros((416, 416, 3), np.uint8), imgsz=416)
                recovery = recovery_detector(self.recovery_checkpoint, self.device, live=True)
                if recovery is not None:
                    recovery.detect(np.zeros((416, 416, 3), np.uint8))
            release = self.calibration.get("release_point")
            times = deque(maxlen=max(10, round(self.fps)))
            stamps = {}
            last = None
            last_stamp = 0.
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.pending is not None or not self.active)
                    if not self.active:
                        return
                    index, stamp, frame = self.pending
                    self.pending = None
                if list(frame.shape[1::-1]) != [width, height]:
                    raise ValueError("Resolution changed. Recalibrate the camera.")
                if time.monotonic() - stamp > .25:
                    continue
                # A long gap breaks the evidence chain. Short drops advance
                # motion prediction without treating guesses as observations.
                reset = last is None or stamp - last_stamp > .12 or index-last > max(3, round(.12*self.fps))
                if reset:
                    search = AdaptiveBallSearch(detector, self.color_mode, self.focused, release, recovery,flight_net)
                    tracker = BallCandidateTracker(max(2, round(.15*self.fps)), width, release)
                    online = OnlineBounce(self.calibration, self.fps, width, height, self.review_filter)
                else:
                    for _ in range(last+1, index):
                        tracker.update([])
                last, last_stamp = index, stamp
                stamps[index] = stamp
                while len(stamps) > online.rows.maxlen:
                    stamps.pop(next(iter(stamps)))
                row = measure_frame(frame, index, search, tracker, self.alignment)
                contact = online.update(row)
                # Off-pitch motion or return throws must not overwrite a
                # delivery on the live scoreboard. Clip review retains them.
                if contact and contact["unverified_play"]:
                    contact = None
                lost = None if contact else online.interrupted()
                if lost:
                    lost["timestamp"] = time.time()
                now = time.monotonic()
                times.append(now)
                if contact:
                    if contact["frame"] in stamps:
                        contact["latency_ms"] = round((now - stamps[contact["frame"]]) * 1000)
                    contact["timestamp"] = time.time()
                primary = next((t for t in tracker.tracks if t.track_id == tracker.primary_id), None)
                trail = list(primary.trail) if primary else []
                detection = primary.detection if primary and not primary.missed else None
                support = row.get("impact_spot") or row.get("flight") or row.get("bridge_spot")
                visual = support["spot"] if detection is None and support else None
                if visual and row.get("impact_spot"):
                    trail = [(r["frame"], *r["impact_spot"]["spot"][:2]) for r in tracker.impact_rows
                             if r.get("impact_spot", {}).get("id") == support["id"]]
                elif visual and row.get("flight"):
                    trail = [(p["frame"], *p["spot"][:2]) for p in tracker.flight.samples]
                elif visual:
                    trail.extend((r["frame"], *r["bridge_spot"]["spot"][:2]) for r in tracker.impact_rows
                                 if r.get("bridge_spot", {}).get("id") == support["id"]
                                 and (not trail or r["frame"] > trail[-1][0]))
                if (not detection and not visual and search.temporal is not None
                        and search.temporal.confirmed and row["primary_id"] == search.temporal.identity):
                    detection = search.temporal.samples[-1][1]
                    trail = [(t, *d.center) for t, d, _ in search.temporal.samples]
                with self.condition:
                    if not self.active:
                        return
                    self.preview = (frame, index, trail, detection, visual, stamp, row.get("pitch_view"))
                    self.state.update(status="running", processed=self.state["processed"]+1,
                                      alignment=(row.get("pitch_view") or {}).get("alignment"),
                                      temporal_model_version=search.temporal.model["version"] if search.temporal else None,
                                      frame_age_ms=round((now-stamp)*1000),
                                      fps=round((len(times)-1)/max(.001, now-times[0]), 1),
                                      measured=detection is not None, visual=bool(visual))
                    if reset or contact or lost:
                        self.state["contact"] = contact
                        self.state["lost"] = lost
                    # Only the current tracks are needed in a continuous stream.
                    tracker.displayed_ids.clear()
                    tracker.confirmed_ids.clear()
        except Exception as exc:
            self.stop(str(exc))
