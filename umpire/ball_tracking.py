"""Track ball detector candidates through a selected video interval.

Detect and associate candidates on every source frame. Report early contact
estimates separately from the recovered, linked and rendered review.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import subprocess
import imageio_ffmpeg
from pathlib import Path
import math
import time
import json

import cv2
import numpy as np

from .detector import Detection, FullFrameFallback, YoloDetector
from .ball_appearance import (follows_background, isolated_motion, preceding_streak, rejection_reason, tiny_turn_patch,
                              tiny_turn_point, visible_lower_edge)
from .ball_search import AdaptiveBallSearch, accelerating_target, recover_track_onsets, recover_track_ends
from .trajectory import build_trajectories
from .bounce_review import bounce_events_for_trace, draw_bounce_marker
from .tracklet_linking import link_trace, path_id, primary_path
from .online_bounce import OnlineBounce
from .video_frames import advance_source_frames, source_frame_count
from .visual_flight import VisualFlight
from .fast_rebound import FastRebound
from .flight_net import FlightDetector, load_candidate
from .continuity import follow_gap, recover_turn
from .impact import impact_turn, support_descent
from .midline import needs_alignment
from .pitch_alignment import PitchAlignment, marker_at_view
from .temporal_detector import TemporalDetector, model_for

# A single CPU task overlaps each GPU pass. The result is consumed on that
# same exposure, so this cannot build a queue of past frames.
_pitch_worker = ThreadPoolExecutor(max_workers=1,thread_name_prefix="pitch")


@dataclass
class CandidateTrack:
    track_id: int
    detection: Detection
    center: np.ndarray
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))
    hits: int = 1
    missed: int = 0
    confirmed: bool = False
    trail: list[tuple[int, float, float]] = field(default_factory=list)
    peak_confidence: float = 0.0
    origin: np.ndarray | None = None
    background_steps: int = 0


class BallCandidateTracker:
    """Greedy constant-velocity association for per-frame YOLO candidates."""

    def __init__(self, max_gap: int = 4, frame_width: int = 1920,
                 release_point=None) -> None:
        self.max_gap = max_gap
        self.frame_width = frame_width
        self.release_point = np.asarray(release_point, dtype=float) if release_point is not None else None
        self.frame_index = -1
        self.previous_frame = None
        self.previous_index = None
        self.pending_tiny_turn = None
        self.flight = VisualFlight()
        self.fast_rebound = FastRebound()
        self.impact_rows = deque(maxlen=18)
        self.next_id = 1
        self.tracks: list[CandidateTrack] = []
        self.primary_id: int | None = None
        self.displayed_ids: set[int] = set()
        self.confirmed_ids: set[int] = set()

    @property
    def visible_tracks(self) -> list[CandidateTrack]:
        return [t for t in self.tracks if t.track_id == self.primary_id and not t.missed and t.confirmed]

    def motion_supported(self, detection: Detection) -> bool:
        """Narrow appearance exception along the confirmed primary's motion."""
        for track in self.tracks:
            if (track.track_id!=self.primary_id or not track.confirmed or track.missed>2
                    or detection.conf<.20 or np.linalg.norm(track.velocity)<2):
                continue
            if max(detection.area,track.detection.area)/max(1,min(detection.area,track.detection.area))>3:
                continue
            predicted = track.center + track.velocity*(track.missed+1)
            gate = max(12, min(self.frame_width*.025,
                              np.linalg.norm(track.velocity)*.8 + min(detection.width, detection.height)))
            if np.linalg.norm(detection.center-predicted) <= gate:
                return True
            # At a bounce the vertical extrapolation can overshoot by a ball
            # diameter. Require continued sideways motion and a strong box
            # very close to the last measured height before relaxing contrast.
            dx, dy = detection.center - track.center
            vx, vy = track.velocity
            diameter = min(detection.width, detection.height)
            if (not track.missed and detection.conf >= .35 and vy > .6 * diameter
                    and abs(vx) > .25 * diameter and abs(dy) <= .5 * diameter
                    and .65 < dx / vx < 1.65):
                return True
        return False

    def _moving(self, track: CandidateTrack) -> bool:
        recent = np.array([[x, y] for _, x, y in track.trail[-6:]], dtype=float)
        if len(recent) < 3:
            return False
        displacement = float(np.linalg.norm(recent[-1] - recent[0]))
        distance = float(np.linalg.norm(np.diff(recent, axis=0), axis=1).sum())
        diameter = min(track.detection.width, track.detection.height)
        # A lens reflection can make adjacent detector boxes creep a few
        # pixels while the light itself never travels like a ball. Weak
        # detections on a carried bat must travel beyond their own extent.
        return (displacement >= max(4, 1.25*diameter if track.peak_confidence < .35 else 0,
                                    track.detection.width * .7,
                                    track.detection.height * .7,
                                    min(0.006 * self.frame_width, 1.5 * diameter))
                and displacement >= distance * 0.5)

    @staticmethod
    def _stationary(track: CandidateTrack) -> bool:
        """Retire a stale focus when a track has latched onto a fixed object."""
        if track.background_steps>=2:
            return True
        if len(track.trail) < 4:
            return False
        recent = track.trail[-4:]
        radius = max(2., .2*min(track.detection.width, track.detection.height))
        return all(math.hypot(x-track.center[0], y-track.center[1]) <= radius
                   for _, x, y in recent)

    def _release_supported(self, track: CandidateTrack) -> bool:
        """A compact moving path starting near a calibrated bowler release."""
        if self.release_point is None or not np.isfinite(self.release_point).all() or track.hits < 3:
            return False
        recent = np.array([[x,y] for _,x,y in track.trail], dtype=float)
        diameter = max(track.detection.width,track.detection.height)
        origin = track.origin if track.origin is not None else recent[0]
        return (np.linalg.norm(origin-self.release_point) <= max(35, self.frame_width*.08)
                and np.linalg.norm(recent[-1]-origin) >= max(8,diameter)
                and track.peak_confidence >= .5)

    def _uneven_exposure(self, track, detection):
        """Retain an accelerating approach through repeated or skipped exposures."""
        if (track.track_id!=self.primary_id or not track.confirmed or track.missed
                or len(track.trail)<5 or detection.conf<.12):
            return False
        size=min(track.detection.width,track.detection.height)
        if size<3 or not .45<=detection.area/max(1,track.detection.area)<=3:
            return False
        step=detection.center-track.center
        distance=np.linalg.norm(step)
        recent=np.asarray(track.trail[-9:])
        if np.max(np.diff(recent[:,0]))>2:
            return False
        moves=np.diff(recent[:,1:],axis=0)
        moving=np.linalg.norm(moves,axis=1)>.18*size
        if moving.all() or moving.sum()<3:
            return False
        steps=moves[moving][-3:]
        lengths=np.linalg.norm(steps,axis=1)
        axis=steps.sum(axis=0)
        axis/=max(1,np.linalg.norm(axis))
        if (axis[1]<.55 or np.min(steps@axis/lengths)<.92 or
                max(lengths)<size or max(lengths)>self.frame_width*.25):
            return False
        # A held frame after a large step is still a measurement. A new
        # location must stay in the narrow incoming corridor.
        if distance<.18*size:
            return True
        return (distance<=min(.24*self.frame_width,3.3*max(lengths)+.5*size)
                and step@axis>.96*distance and abs(step[0]*axis[1]-step[1]*axis[0])<.85*size)

    def update(self, detections: list[Detection], frame=None, index=None) -> dict[int, CandidateTrack]:
        self.frame_index += 1
        pairs = []
        for track_index, track in enumerate(self.tracks):
            predicted = track.center + track.velocity * (track.missed + 1)
            accelerated = accelerating_target(track) if track.track_id == self.primary_id else None
            for detection_index, detection in enumerate(detections):
                point = detection.center
                if track.confirmed and detection.conf < .25 and len(track.trail) >= 4:
                    # A repeated exposure can flatten the velocity estimate.
                    # Do not let a weak box far to the side of an established
                    # descent turn a wicket or a shirt into a rebound.
                    _, old_x, old_y = track.trail[-4]
                    size = min(track.detection.width, track.detection.height)
                    if (track.center[1]-old_y > size and abs(track.center[0]-old_x) < size
                            and abs(point[0]-predicted[0]) > 2*size
                            and point[1] < track.center[1]-.5*size):
                        continue
                size_ratio = max(detection.area, track.detection.area) / max(1, min(detection.area, track.detection.area))
                if size_ratio > 5:
                    # A ball leaving the view can lose most of its width in
                    # the last box. Keep a high-confidence partial measurement
                    # only if it matches the outgoing primary's edge and height.
                    near_edge = ((detection.x1 <= 2 and track.velocity[0] < 0)
                                 or (detection.x2 >= self.frame_width-2 and track.velocity[0] > 0))
                    if not (near_edge and track.track_id == self.primary_id and not track.missed
                            and detection.conf >= .3 and size_ratio <= 10
                            and detection.width < track.detection.width
                            and .5 <= detection.height / max(1, track.detection.height) <= 1.5
                            and np.linalg.norm(predicted-point) <= max(12, track.detection.width*.6)):
                        continue
                distance = float(np.linalg.norm(point - predicted))
                if accelerated is not None and size_ratio <= 3 and detection.conf >= .18:
                    # Preserve the ordinary hypothesis if the ball turned early.
                    distance = min(distance, float(np.linalg.norm(point-accelerated)) + .2*detection.width)
                box_scale = max(12.0, math.hypot(detection.width, detection.height) * 2.5)
                gate = min(self.frame_width * .12,
                           max(self.frame_width * .03, box_scale, float(np.linalg.norm(track.velocity)) * 1.5)
                           * math.sqrt(track.missed + 1))
                if distance <= gate:
                    pairs.append((distance / gate - 0.03 * detection.conf, track_index, detection_index))
                elif self._uneven_exposure(track,detection):
                    pairs.append((1.05,track_index,detection_index))
                elif track.confirmed and track.missed <= 1 and detection.conf >= .30:
                    # A bounce or bat contact invalidates the old velocity.
                    # A strong nearby measurement can reset it, within a bound.
                    turn_gate = min(self.frame_width*.10, max(self.frame_width*.025,
                                    float(np.linalg.norm(track.velocity))*1.8,
                                    math.hypot(detection.width, detection.height)*3))
                    nearby = float(np.linalg.norm(point-track.center))
                    if nearby <= turn_gate:
                        pairs.append((1.1 + nearby/turn_gate, track_index, detection_index))

        used_tracks: set[int] = set()
        used_detections: set[int] = set()
        assignments: dict[int, CandidateTrack] = {}
        for _, track_index, detection_index in sorted(pairs):
            if track_index in used_tracks or detection_index in used_detections:
                continue
            track = self.tracks[track_index]
            detection = detections[detection_index]
            if frame is not None:
                history=self.fast_rebound.history
                previous=history[-1-track.missed] if len(history)>track.missed else None
                locked=(previous is not None and previous[1]["frame"]==index-track.missed-1
                        and previous[0].shape==frame.shape and
                        follows_background(previous[0],frame,track.detection,detection))
                track.background_steps=track.background_steps+1 if locked else 0
            point = detection.center
            measured = (point - track.center) / (track.missed + 1)
            turned = float(np.dot(measured, track.velocity)) < 0
            track.velocity = measured if track.hits == 1 or turned else 0.25 * track.velocity + 0.75 * measured
            track.center = point
            track.detection = detection
            track.hits += 1
            track.peak_confidence = max(track.peak_confidence, detection.conf)
            track.missed = 0
            track.trail.append((self.frame_index, float(point[0]), float(point[1])))
            track.trail = track.trail[-32:]
            if track.background_steps<2:
                track.confirmed = track.confirmed or (track.peak_confidence >= .30 and self._moving(track)) or self._release_supported(track)
            assignments[detection_index] = track
            used_tracks.add(track_index)
            used_detections.add(detection_index)

        for index, track in enumerate(self.tracks):
            if index not in used_tracks:
                track.missed += 1
        self.tracks = [track for track in self.tracks if track.missed <= (self.max_gap if track.confirmed else 2)]

        for detection_index, detection in enumerate(detections):
            if detection_index in used_detections:
                continue
            # Weak release measurements may start tentative paths. They stay
            # invisible until movement and at least one strong hit confirm them.
            if detection.conf < .10 or len(self.tracks) >= 12:
                continue
            center = detection.center
            track = CandidateTrack(self.next_id, detection, center,
                                   trail=[(self.frame_index, float(center[0]), float(center[1]))],
                                   peak_confidence=detection.conf,origin=center.copy())
            self.next_id += 1
            self.tracks.append(track)
            assignments[detection_index] = track
        candidates = [t for t in self.tracks if t.confirmed and not t.missed and not self._stationary(t)]
        primary = next((t for t in self.tracks if t.track_id == self.primary_id), None)
        if primary is not None and self._stationary(primary):
            primary = None
        # A stale primary must not hide a newly confirmed ball for the rest of
        # its gap allowance. Keep one missing frame for brief occlusions.
        stronger_new_path = (primary is not None and any(
            t.track_id != primary.track_id and t.hits >= 3
            and t.peak_confidence >= primary.peak_confidence + .20
            for t in candidates))
        release_handoff = (primary is not None and not self._release_supported(primary)
            and any(t.track_id != primary.track_id and self._release_supported(t)
                    and t.detection.area <= primary.detection.area*.7
                    and t.peak_confidence >= primary.peak_confidence-.1
                    for t in candidates))
        if primary is None or (primary.missed >= 2 and candidates) or stronger_new_path or release_handoff:
            # After a bounce or bat contact the true ball may form a fresh
            # tracklet. Long-lived, weak detections on turf must not win just
            # because they accumulated more hits than the new airborne ball.
            preferred = ([t for t in candidates if t.track_id != primary.track_id
                          and self._release_supported(t)
                          and t.detection.area <= primary.detection.area*.7]
                         if release_handoff else candidates)
            self.primary_id = max(preferred,
                key=lambda t: (t.peak_confidence, t.detection.conf, min(t.hits, 8)),
            ).track_id if preferred else None
        self.displayed_ids.update(t.track_id for t in self.visible_tracks)
        self.confirmed_ids.update(t.track_id for t in self.tracks if t.confirmed)
        return assignments


def _draw_trail(output, tail, current_frame, fps):
    # Broadcast-style trail, still tied to the saved 2D measurements. Do not
    # curve across a bounce or bat contact or make missing frames look observed.
    scale = max(.65, output.shape[1]/1920)
    lifetime = max(1, round(fps*1.2))
    tail = [point for point in tail if current_frame-point[0] <= lifetime]
    strokes = []
    for a, b in zip(tail, tail[1:]):
        gap = b[0]-a[0]
        fitted = len(a) > 3 and len(b) > 3
        if fitted and a[4] != b[4] and gap != 1:
            continue
        if gap > max(2, round(fps*.15)):
            continue
        pa, pb = np.array(a[1:3]), np.array(b[1:3])
        age = max(0., 1-(current_frame-b[0])/lifetime)
        estimated = fitted and (a[3] == "interpolated" or b[3] == "interpolated") or gap > 1
        base = (48, 58, 245) if not estimated else (55, 183, 245)
        color = tuple(int(v*(.38+.62*age)) for v in base)
        pieces = [(pa, pb)]
        if estimated:
            length = np.linalg.norm(pb-pa)
            steps = max(1, math.ceil(length/max(7, 12*scale)))
            pieces = [(pa+(pb-pa)*i/steps, pa+(pb-pa)*min(1,(i+.6)/steps)) for i in range(steps)]
        for left, right in pieces:
            p1, p2 = tuple(np.round(left).astype(int)), tuple(np.round(right).astype(int))
            strokes.append((p1,p2,color,age,estimated))
    # Render each layer across the whole path to avoid seams at segment joins.
    for p1,p2,_,age,_ in strokes:
        cv2.line(output,p1,p2,(17,20,42),max(3,round((7+2*age)*scale)),cv2.LINE_AA)
    for p1,p2,color,age,_ in strokes:
        cv2.line(output,p1,p2,color,max(2,round((4+2*age)*scale)),cv2.LINE_AA)
    for p1,p2,_,age,estimated in strokes:
        if not estimated:
            cv2.line(output,p1,p2,(155,170,255),max(1,round((1+age)*scale)),cv2.LINE_AA)


def draw_visual_position(image, spot):
    x, y, w, h = spot
    center = (round(x), round(y))
    radius = max(7, round(.6*max(w,h))+3)
    cv2.circle(image, center, radius, (15, 25, 35), 4, cv2.LINE_AA)
    cv2.circle(image, center, radius, (245, 224, 50), 2, cv2.LINE_AA)


def _paint(frame: np.ndarray, tracker: BallCandidateTracker, current_frame=0, fps=30,
           history=None, estimate=None, smoothed=False, visual=None) -> np.ndarray:
    output = frame.copy()
    scale = max(.65, output.shape[1]/1920)
    tracks = tracker.visible_tracks
    if history:
        _draw_trail(output, history, current_frame, fps)
    for track in tracks:
        if not history:
            _draw_trail(output, track.trail, current_frame, fps)
        detection = track.detection
        x, y = (int(round(v)) for v in detection.center)
        radius = max(7, round(.55*max(detection.width, detection.height))+3)
        cv2.circle(output,(x,y),radius,(16,20,36),4,cv2.LINE_AA)
        cv2.circle(output,(x,y),radius,(50,65,240),2,cv2.LINE_AA)
        label = "MOTION + YOLO" if track.track_id < 0 else f"BALL {detection.conf:.0%}"
        font_scale = .46*scale
        (tw,th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        lx = max(0,min(output.shape[1]-tw-12,x+radius+8))
        ly = max(th+8,min(output.shape[0]-baseline-6,y-th-4))
        cv2.rectangle(output,(lx-4,ly-th-5),(lx+tw+5,ly+baseline+3),(18,24,34),-1)
        cv2.putText(output,label,(lx,ly),cv2.FONT_HERSHEY_SIMPLEX,font_scale,(225,235,255),1,cv2.LINE_AA)
    if estimate is not None:
        point = tuple(np.round(estimate).astype(int))
        cv2.circle(output, point, max(5,round(9*scale)), (60,180,240), max(1,round(2*scale)), cv2.LINE_AA)
    state = "BALL LOCATED" if tracks else "ESTIMATED - SHORT GAP" if estimate is not None else "SEARCHING - BALL NOT CONFIRMED"
    if visual:
        draw_visual_position(output, visual)
        state = "VISUAL TRACK"
    cv2.rectangle(output, (12,12), (round(385*scale),round(78*scale)+12), (22,32,42), -1)
    cv2.putText(output, state, (round(24*scale),round(38*scale)+6), cv2.FONT_HERSHEY_SIMPLEX,
                .57*scale, (80,250,170) if tracks else (180,200,215), max(1,round(scale)), cv2.LINE_AA)
    legend = "Red: fitted path   Amber: gap" if smoothed else "Red: observed path   Amber: gap"
    cv2.putText(output, legend, (round(24*scale),round(62*scale)+6),
                cv2.FONT_HERSHEY_SIMPLEX, .45*scale, (205,220,230), 1, cv2.LINE_AA)
    return output


def render_tracking_clip(source, start_frame, trace_path, output, fps, width, height, confirmed_ids, cancelled,
                 trajectory_mode="smooth", saved_events=None, review_filter=None, alignment=None):
    """Render confirmed paths using recorded detections, including their onset.

    Offline confirmation can label the first two measured points of a path
    after the third point corroborates it. No synthetic boxes fill missed frames.
    """
    rows = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    fitted, statistics = build_trajectories(rows, confirmed_ids, fps, width) if trajectory_mode == "smooth" else ({}, {})
    bounce_events = bounce_events_for_trace(trace_path,rows,fps,width,height,saved_events,review_filter)
    statistics.update(bounce_events=bounce_events,bounce_candidates=len(bounce_events),bounce_review_version="source-frames-v2")
    # Retain provenance separately; raw detector traces are untouched.
    output.with_suffix(".trajectory.jsonl").write_text("".join(json.dumps(item)+"\n" for _,item in sorted(fitted.items())), encoding="utf-8")
    capture = cv2.VideoCapture(str(source))
    writer = None
    try:
        if not capture.isOpened():
            raise RuntimeError("Could not open the video for tracking playback export")
        # Encode browser-ready H.264 directly, avoiding an intermediate MP4,
        # a second lossy encode and a second read of the entire rendered clip.
        writer = subprocess.Popen([
            imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
            "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
            "-preset", "veryfast", "-crf", "18", "-movflags", "+faststart", str(output),
        ], stdin=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if start_frame:
            advance_source_frames(capture, 0, start_frame, cancelled.is_set)
        painter = BallCandidateTracker(frame_width=width)
        history = {}
        last_id = None
        tracked_frames = 0
        statistics["visual_frames"] = 0
        statistics["impact_frames"] = 0
        path_ids = {o["id"]: path_id(o) for r in rows for o in r["observations"]}
        approaches = {f: (event["track_id"], spot) for event in bounce_events
                      if event.get("method") == "motion-supported-rebound"
                      for f, *spot in event["motion_samples"]}
        if rows:
            for row in rows:
                if cancelled.is_set():
                    break
                ok, frame = capture.read()
                if not ok:
                    frame = _retry_source_frame(capture, source, row["frame"], cancelled)
                    if frame is None:
                        break
                candidates = [{**item,"id":path_id(item)} for item in row["observations"] if path_id(item) in confirmed_ids]
                primary = next((item for item in candidates if item["id"] == primary_path(row)), None)
                if primary is None and primary_path(row) is None and candidates:
                    primary = max(candidates, key=lambda item: item["confidence"])
                painter.tracks = []
                estimate = None
                support = (row.get("impact_spot") or row.get("flight") or row.get("bridge_spot")
                           ) if trajectory_mode == "smooth" else None
                if not support and trajectory_mode == "smooth" and row["frame"] in approaches:
                    identity, spot = approaches[row["frame"]]
                    support = {"id": identity, "spot": spot}
                visual = None
                fitted_point = None
                if fitted:
                    identity = primary["id"] if primary else primary_path(row) or last_id
                    fitted_point = fitted.get((row["frame"], identity))
                    if fitted_point is not None and fitted_point["kind"] == "rejected":
                        primary = None
                    elif fitted_point is not None:
                        last_id = identity
                        point = fitted_point["point"]
                        tail = history.setdefault(identity, [])
                        tail.append((row["frame"], *point, fitted_point["kind"], fitted_point["segment"]))
                        del tail[:-max(32, round(fps*1.2))]
                        if fitted_point["kind"] == "interpolated":
                            estimate = point
                            primary = None
                if primary:
                    detection = Detection(*primary["box"], primary["confidence"])
                    point = detection.center
                    tail = history.setdefault(primary["id"], [])
                    if not fitted:
                        tail.append((row["frame"], float(point[0]), float(point[1])))
                        del tail[:-max(32, round(fps*1.2))]
                    painter.tracks = [CandidateTrack(primary["id"], detection, point, confirmed=True, trail=tail)]
                    painter.primary_id = primary["id"]
                    last_id = primary["id"]
                    tracked_frames += 1
                elif support:
                    visual = support["spot"]
                    last_id = path_ids.get(support["id"], support["id"])
                    tail = history.setdefault(last_id, [])
                    if tail and tail[-1][0] == row["frame"]:
                        tail.pop()
                    segment = tail[-1][4] if tail and len(tail[-1]) > 4 else 0
                    tail.append((row["frame"], *visual[:2], "visual", segment))
                    del tail[:-max(32, round(fps*1.2))]
                    estimate = None
                    statistics["visual_frames"] += 1
                    statistics["impact_frames"] += int("impact_spot" in row)
                if alignment:
                    for event in bounce_events:
                        if row["frame"] == event["frame"]:
                            event.update((row.get("pitch_view") if alignment.manual else None) or alignment.measure(frame))
                painted = _paint(frame, painter, row["frame"], fps, history.get(last_id),
                                 estimate, smoothed=trajectory_mode == "smooth", visual=visual)
                if alignment and row.get("pitch_view"):
                    alignment.draw(painted,row["pitch_view"])
                for event in bounce_events:
                    if 0 <= row["frame"]-event["frame"] <= round(fps*3):
                        marker=marker_at_view(event,row.get("pitch_view"))
                        if marker:
                            draw_bounce_marker(painted,marker)
                writer.stdin.write(np.ascontiguousarray(painted))
        writer.stdin.close()
        if writer.wait(timeout=60) and not cancelled.is_set():
            raise RuntimeError("Could not encode tracking video")
        output.with_suffix(".bounces.json").write_text(json.dumps(bounce_events,indent=2),encoding="utf-8")
        return tracked_frames, statistics
    finally:
        capture.release()
        if writer is not None and writer.poll() is None:
            writer.kill()
            writer.wait()
            writer.stdin.close()


@lru_cache(maxsize=3)
def tracking_detector(checkpoint, modified, imgsz, confidence, device, live=False):
    """Keep warmed models for the single operator. Never reuse track state."""
    detector = YoloDetector(str(checkpoint), imgsz=imgsz, conf=confidence, device=device)
    if imgsz == 960 and confidence <= .10:
        detector.temporal_model = model_for(Path(checkpoint))
    detector.enable_replay(live=live)
    return detector


def recovery_detector(checkpoint, device, *, live=False):
    if checkpoint is None:
        return None
    path = Path(checkpoint).resolve()
    return tracking_detector(path, path.stat().st_mtime_ns, 416, .10, device, live=live)


def measure_frame(frame, index, search, tracker, alignment=None):
    """One causal detector/tracker step shared by recordings and live capture."""
    view=None
    if alignment and alignment.manual:
        pending_view=_pitch_worker.submit(alignment.measure,frame)

        def apply_view():
            nonlocal view
            if view is None:
                view=pending_view.result()
                alignment.follow(view,search,tracker)

        raw=search.detect(frame,tracker,before_release=apply_view)
        apply_view()
    else:
        raw=search.detect(frame,tracker)
    detections, audited = [], []
    adjacent = (tracker.previous_index == index-1 and tracker.previous_frame.shape == frame.shape)
    for detection in raw:
        supported = search.color_mode == "lime" and tracker.motion_supported(detection)
        reason = rejection_reason(frame, detection, search.color_mode,
                                  motion_supported=supported)
        audit = detection.to_dict()
        # On a floodlit pitch the ball can be darker than the surface.
        # Keep an isolated moving YOLO box tentative until motion confirms
        # it. A complete loss of hue also needs a confirmed path prediction.
        if (adjacent and ((reason == "turf_contrast" and detection.conf >= .15)
                          or (reason == "colour" and detection.conf >= .18))
                and isolated_motion(tracker.previous_frame, frame, detection,
                                    require_lime=reason == "colour" and not (supported and detection.conf >= .25))):
            audit["motion_override"] = reason
            reason = None
        if (adjacent and reason in ("colour", "turf_contrast")
                and tracker.flight.supports_faded_ball(frame, tracker.previous_frame, index,
                                                       tracker.primary_id, detection)):
            reason = None
        audited.append({**audit, "rejected": reason})
        if not reason:
            detections.append(detection)
    recovered_box=None
    history=tracker.fast_rebound.history
    if (not detections and adjacent and isinstance(getattr(search,"flight_net",None),FlightDetector)
            and len(history)>=2 and history[-2][1]["frame"]==index-2):
        primary=next((t for t in tracker.tracks if t.track_id==tracker.primary_id
                      and t.confirmed and t.missed<=2),None)
        target=None if primary is None else primary.center+primary.velocity*(primary.missed+1)
        recovered_box=search.flight_net.recover((history[-2][0],tracker.previous_frame,frame),
                                                search.proposals,search,target)
        if recovered_box is not None:
            detections.append(recovered_box)
            audited.append({**recovered_box.to_dict(),"rejected":None,"search":"flight_yolo"})
    assignments = tracker.update(detections,frame,index)
    observations = [{"id": track.track_id, "box": list(track.detection.box),
                     "confidence": track.detection.conf} for track in assignments.values()]
    row = {"frame": index, "detections": audited, "observations": observations,
           "primary_id": tracker.primary_id}
    if view is not None:
        row["pitch_view"]=view
    elif alignment:
        row["pitch_view"]={"alignment":alignment.check(frame),"pitch_motion":None}
    recovered = tracker.fast_rebound.update(frame, row, assignments, tracker.tracks)
    if recovered is not None:
        recovered.confirmed = True
        tracker.confirmed_ids.add(recovered.track_id)
        tracker.displayed_ids.add(recovered.track_id)
        tracker.primary_id = row["primary_id"] = recovered.track_id
    pending, tracker.pending_tiny_turn = tracker.pending_tiny_turn, None
    if (pending and adjacent and pending[0] == tracker.primary_id
            and not any(o["id"] == pending[0] for o in observations)):
        point = tiny_turn_point(pending[1], tracker.previous_frame, frame)
        if point is not None:
            row["tiny_turn"] = point
    for item, track in zip(observations, assignments.values()):
        if track.background_steps>=2:
            item["background_locked"]=True
        if track.detection is recovered_box:
            item["search"]="flight_yolo"
        if track.hits == 1 and item["confidence"] >= .3 and adjacent:
            streak = preceding_streak(tracker.previous_frame, frame, item["box"])
            if streak:
                item["streak"] = streak
        if item["id"] == tracker.primary_id:
            if (adjacent and len(track.trail) >= 6 and track.velocity[1] > 2
                    and track.trail[-1][0] - track.trail[-3][0] > 2):
                patch = tiny_turn_patch(tracker.previous_frame, track.detection)
                if patch:
                    tracker.pending_tiny_turn = (item["id"], patch)
            evidence = {}
            edge = visible_lower_edge(frame, item["box"], evidence=evidence)
            if edge is not None:
                item["visible_edge"] = edge
                item["edge_evidence"] = evidence
    primary = next((t for t in assignments.values() if t.track_id == tracker.primary_id), None)
    if not adjacent:
        tracker.flight = VisualFlight()
    tracker.flight.update(frame, row, primary, tracker.max_gap, tracker.previous_frame if adjacent else None)
    if not adjacent:
        tracker.impact_rows.clear()
    tracker.impact_rows.append(row)
    if row["primary_id"] is not None:
        support_descent(tracker.fast_rebound.history)
        event = impact_turn(tracker.impact_rows)
        if event:
            # A slowdown may precede a stronger rebound. Keep the hint
            # separate so it never prevents later recovery on this flight.
            key = "slowdown_hint" if event["method"] == "interrupted-approach" else "fast_rebound"
            row[key] = event
    # The full-view pass already evaluated these predictions. A separate
    # motion model can recover a coherent weak track, without changing the
    # next YOLO search or the confidence of any box.
    temporal = getattr(search, "temporal", None)
    if isinstance(temporal, TemporalDetector):
        history = tracker.fast_rebound.history
        older = history[-3][0] if adjacent and len(history) >= 3 else None
        sample = temporal.update(index, frame, tracker.previous_frame, older, search.proposals)
        if sample and row["primary_id"] is None and not row.get("flight"):
            observations.append(sample)
            if temporal.confirmed:
                tracker.displayed_ids.add(sample["id"])
                row["primary_id"] = sample["id"]
                search.stats["temporal_hits"] += 1
    # The bounded pixel history includes this frame and any weak-track
    # observations just accepted. Do not feed these cues back to YOLO.
    if row["primary_id"] is not None and row["primary_id"] >= 0:
        history = tracker.fast_rebound.history
        follow_gap(history)
        if turn := recover_turn(history):
            row["bridge_turn"] = turn
    tracker.previous_frame, tracker.previous_index = frame, index
    return row


def _retry_source_frame(capture, source, index, cancelled):
    """Reopen once at the exact ordinal. Never skip, pad or replace a lost delivery frame."""
    if cancelled.is_set():
        return None
    if capture.open(str(source)):
        if not advance_source_frames(capture, 0, index, cancelled.is_set):
            return None
        ok, frame = capture.read()
        if ok:
            return frame
    raise ValueError(f"Could not decode source frame {index} after reopening the recording. "
                     "Check the file for damage or export a fresh copy.")


def track_clip(source: Path, start_frame: int, end_frame: int, checkpoint: Path,
               output: Path, fps: float, imgsz: int, confidence: float,
               device: str, cancelled, progress, color_mode: str = "lime",
               small_ball_search: bool = True, trajectory_mode: str = "smooth",
               release_point=None, calibration=None, on_contact=None, recovery_checkpoint=None,
               fallback_checkpoint=None, review_filter=None, flight_checkpoint=None) -> dict:
    """Run detector-only tracking and write a playable annotated clip."""
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {source}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0 or fps <= 0:
        capture.release()
        raise ValueError("The selected video has invalid size or frame rate")

    output.parent.mkdir(parents=True, exist_ok=True)
    trace_path = output.with_suffix(".tracks.jsonl")
    tracker = BallCandidateTracker(max_gap=max(2, round(fps * .15)), frame_width=width,
                                   release_point=release_point)
    processed = detections_count = raw_count = 0
    rejections = Counter()
    started = time.perf_counter()
    online = OnlineBounce(calibration, fps, width, height, review_filter) if on_contact else None
    alignment = None
    tail_missing = 0
    try:
        modified = checkpoint.stat().st_mtime_ns if checkpoint.is_file() else None
        detector = tracking_detector(checkpoint.resolve(), modified, imgsz, min(confidence, .10), device)
        if fallback_checkpoint is not None and small_ball_search:
            path = Path(fallback_checkpoint).resolve()
            specialist = tracking_detector(path, path.stat().st_mtime_ns, imgsz, .20, device)
            detector = FullFrameFallback(detector, specialist)
        recovery = recovery_detector(recovery_checkpoint, device) if small_ball_search else None
        initial_calls = detector.calls
        search = AdaptiveBallSearch(detector, color_mode, enabled=small_ball_search,
                                    release_point=release_point if small_ball_search else None,
                                    recovery=recovery,flight_net=load_candidate(flight_checkpoint,device,(width,height)))
        if needs_alignment(calibration):
            reference = int(calibration.get("reference_frame",0))
            if reference != start_frame:
                # Never seek the inference decoder away from its current ordinal.
                from .annotation_store import FrameReader
                reader = FrameReader()
                try:
                    alignment = PitchAlignment(reader.read(Path(source), reference), calibration)
                finally:
                    reader.close()
        if start_frame:
            advance_source_frames(capture, 0, start_frame, cancelled.is_set)
        with trace_path.open("w", encoding="utf-8") as trace:
            for source_index in range(start_frame, end_frame):
                if cancelled.is_set():
                    break
                ok, frame = capture.read()
                if not ok:
                    # A stale range or inaccurate packet count can survive
                    # preflight. Trim only at an independently decoded EOF.
                    if cancelled.is_set():
                        break
                    actual = source_frame_count(source)
                    if processed and actual == source_index:
                        tail_missing = end_frame - source_index
                        end_frame = source_index
                        break
                    frame = _retry_source_frame(capture, source, source_index, cancelled)
                    if frame is None:
                        break
                if source_index == start_frame and alignment is None and needs_alignment(calibration):
                    alignment = PitchAlignment(frame, calibration)
                row = measure_frame(frame, source_index, search, tracker, alignment)
                if online and (contact := online.update(row)):
                    on_contact(contact)
                trace.write(json.dumps(row) + "\n")
                processed += 1
                raw_count += len(row["detections"])
                rejected = [d["rejected"] for d in row["detections"] if d["rejected"]]
                rejections.update(rejected)
                detections_count += len(row["detections"]) - len(rejected)
                progress(processed, end_frame - start_frame, detections_count)
        if processed == 0 and not cancelled.is_set():
            raise ValueError("No frames could be decoded in the selected clip range")
    finally:
        capture.release()

    tracking_seconds = time.perf_counter() - started
    if isinstance(detector, FullFrameFallback):
        search.stats.update(fallback_calls=detector.retries, fallback_frames=detector.recovered)
    tracked_frames = 0
    trajectory_statistics = {}
    recovered_frames = 0
    path_ids = tracker.displayed_ids
    tracklet_links = []
    recovered_shot_frames=0
    if small_ball_search and not cancelled.is_set():
        progress(processed, end_frame - start_frame, detections_count, "recovering")
        recovered_frames = recover_track_onsets(source, trace_path, search, tracker.displayed_ids, fps, cancelled)
        detections_count += recovered_frames
        raw_count += recovered_frames
    if not cancelled.is_set():
        path_ids,tracklet_links=link_trace(trace_path,tracker.confirmed_ids,tracker.displayed_ids,fps,width)
    if small_ball_search and not cancelled.is_set():
        progress(processed,end_frame-start_frame,detections_count,"recovering_shots")
        recovered_shot_frames=recover_track_ends(source,trace_path,search,path_ids,fps,cancelled)
        detections_count+=recovered_shot_frames;raw_count+=recovered_shot_frames
    if not cancelled.is_set():
        progress(processed, end_frame - start_frame, detections_count, "rendering")
        tracked_frames, trajectory_statistics = render_tracking_clip(source, start_frame, trace_path, output, fps, width, height,
                                     path_ids, cancelled, trajectory_mode=trajectory_mode, review_filter=review_filter,
                                     alignment=alignment)

    return {
        "processed_frames": processed,
        "candidate_detections": detections_count,
        "track_candidates": len(path_ids),
        "raw_tracklets":len(tracker.confirmed_ids),
        "tracklet_links":tracklet_links,
        "tracked_frames": tracked_frames,
        "recovered_release_frames": recovered_frames,
        "recovered_shot_frames":recovered_shot_frames,
        "raw_detections": raw_count,
        "rejected_detections": dict(rejections),
        "color_mode": color_mode,
        "tracker_version": "full-flight-v24-pitch-motion",
        "temporal_model_version": search.temporal.model["version"] if search.temporal else None,
        "tracking_seconds": round(tracking_seconds, 3),
        "tracking_fps": round(processed / max(tracking_seconds, 1e-6), 1),
        "missing_tail_frames": tail_missing,
        "trajectory_mode": trajectory_mode,
        **trajectory_statistics,
        "search": dict(search.stats),
        "detector_calls": detector.calls - initial_calls + search.stats["recovery_detector_calls"],
        "small_ball_search": small_ball_search,
        "effective_device": str(detector.device),
        "seconds": round(time.perf_counter() - started, 2),
    }
