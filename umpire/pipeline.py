"""Per-frame umpire pipeline for the underarm turf first-bounce rule.

One frame in, one annotated frame out:

    ball detection -> track -> delivery segmentation -> first-bounce estimate
    -> LEGAL / NO-BALL / REVIEW against the calibrated middle line

Only the active rule runs here.  The legacy front-foot and wide-ball judges in
``umpire/judges.py`` are preserved but never called.

Evidence is held in memory as small JPEGs (annotated trail frame, a zoomed
bounce crop, a five-frame strip around the bounce).  No video frame is ever
written to disk.
"""

from __future__ import annotations

import time
from dataclasses import replace
from collections import deque
from typing import Optional

import cv2
import numpy as np

from .activity import ReleaseArea
from .bounce import (BounceDecision, classify_contact, detect_first_bounce,
                     detect_local_contact, judge_first_bounce)
from .delivery import DeliverySegmenter
from .detector import Detectors
from .midline import MiddleLineCalibration
from .settings import UmpireSettings

GREEN = (110, 235, 130)
RED = (80, 80, 255)
AMBER = (60, 190, 255)
WHITE = (245, 245, 245)
GREY = (155, 155, 155)
CYAN = (235, 210, 90)

OUTCOME_COLORS = {"LEGAL": GREEN, "NO_BALL": RED, "REVIEW": AMBER}


def encode_jpeg(image: np.ndarray, quality: int = 85) -> Optional[bytes]:
    if image is None or getattr(image, "size", 0) == 0:
        return None
    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return buffer.tobytes() if ok else None


def batsman_direction(cal: MiddleLineCalibration) -> np.ndarray:
    """Unit image direction pointing from the bowler's side to the batsman's."""
    d = -cal.normal if cal.bowler_is_positive else cal.normal
    return np.asarray(d, dtype=float)


class UmpirePipeline:
    """Ball detection + first-bounce adjudication for recorded video."""

    def __init__(
        self,
        calibration: MiddleLineCalibration,
        settings: Optional[UmpireSettings] = None,
        fps: float = 60.0,
        log=print,
        detectors: Optional[Detectors] = None,
        reference_image: Optional[np.ndarray] = None,
        detector_first: bool = True,
    ) -> None:
        self.cal = calibration
        self.settings = settings or UmpireSettings()
        self.fps = float(fps or 60.0)
        self.detector_first = detector_first
        self.detector_probe_frames = 0
        self.release_rejections = []
        self.release_diagnostics = {
            "proposals": 0,
            "outside_release_gate": 0,
            "no_local_motion": 0,
            "accepted_seeds": 0,
            "departure_rejected": 0,
            "verified_departures": 0,
        }
        self.release_history = deque(maxlen=max(16, round(self.fps * 1.05)))
        self.log = log
        self.detectors = detectors or Detectors(
            ball_weights=self.settings.ball_weights,
            person_weights=self.settings.person_weights,
            ball_imgsz=int(self.settings.ball_imgsz),
            ball_conf=float(self.settings.ball_conf),
            device=str(self.settings.device),
            with_person=False,  # no person model in the active rule
        )
        self.segmenter = DeliverySegmenter(self.settings, direction=batsman_direction(self.cal))

        self.area = None
        self.previous_patch = None
        self.motion_at = -float("inf")
        self.rearm_at = 0
        self.release_retry_until = -1
        self.release_confirmed = False
        self.release_verified_frame = None
        self.reference_image = reference_image
        self.line_offsets = {}
        self.evidence_frames = {}
        self.frame_times = {}
        self.decisions: list[dict] = []
        self.decision_images: dict[int, dict[str, bytes]] = {}
        self.frame_index = 0
        self.processing_fps = 0.0
        self.last_ball: Optional[dict] = None
        self._frame_times: deque[float] = deque(maxlen=30)
        self._last_decision: Optional[dict] = None
        self._last_decision_at = 0.0
        self._last_annotated: Optional[np.ndarray] = None

    # ------------------------------------------------------------------ frames
    def process(self, frame: np.ndarray, frame_idx: Optional[int] = None, time_s: Optional[float] = None,
                *, render_preview: bool = True) -> np.ndarray:
        started = time.perf_counter()
        if frame_idx is not None:
            self.frame_index = int(frame_idx)
        else:
            self.frame_index += 1

        timestamp = time_s if time_s is not None and np.isfinite(time_s) and time_s >= 0 else self.frame_index/self.fps
        self.frame_times[self.frame_index] = float(timestamp)
        self.release_history.append((self.frame_index, frame))
        if self.area is None:
            self.area = ReleaseArea(self.cal, frame.shape[1], frame.shape[0])
            self.segmenter.direction = self.area.axis
        area = self.area
        index = self.frame_index
        patch = area.patch(frame)
        if area.movement(self.previous_patch, patch):
            self.motion_at = index
        self.previous_patch = patch
        predicted = self.segmenter.predicted_center(index)
        prior = self.segmenter.samples
        detections = []
        if predicted is None:
            motion_recent = index - self.motion_at <= max(2, self.fps * 0.35)
            probe = self.detector_first and index % max(1, round(self.fps / 12)) == 0
            if index >= self.rearm_at and probe and not motion_recent:
                self.detector_probe_frames += 1
                detections = self._release_candidates(frame, self.detectors.nearby_ball(
                    frame, area.search_center, max(96, area.search_radius)))
            elif index >= self.rearm_at and motion_recent:
                dense_release = area.foreshortened_release and self.fps <= 30
                if dense_release or index % 2 == 0 or index <= self.release_retry_until:
                    detections = self._release_candidates(frame, self.detectors.nearby_ball(
                        frame, area.search_center, max(96, area.search_radius)))
                if not area.derived and index <= self.release_retry_until:
                    detections.extend(self._release_candidates(frame, self.detectors.ball_detections(frame)))
                    detections = sorted(detections, key=lambda d: d.conf, reverse=True)
        elif area.in_flight(predicted) or self.release_confirmed:
            # Extrapolation can cross the flight boundary a frame before the ball.
            # Check the source frame before ending a verified delivery.
            def eligible(box):
                if not area.in_flight(box.center):
                    return False
                if not self.release_confirmed or not prior:
                    return True
                previous = prior[-1]
                return (box.center - previous.point) @ area.axis >= -max(4, previous.radius_px)

            radius = max(96, int(self.settings.gate_px * 1.5))
            detections = [d for d in self.detectors.nearby_ball(frame, predicted, radius) if eligible(d)]
            if not any(np.linalg.norm(d.center-predicted) <= self.settings.gate_px for d in detections):
                detections.extend(d for d in self.detectors.ball_detections(frame) if eligible(d))
        event = self.segmenter.update(index, detections, frame, allow_event=self.release_confirmed,
                                      flight_crop=self.detectors.nearby_ball if self.release_confirmed else None)
        samples = self.segmenter.samples
        if samples:
            delta = samples[-1].point - samples[0].point
            progress = float(delta @ area.axis)
            if not self.release_confirmed:
                # The ball can be visible in the hand well before release. Find
                # the start of sustained departure inside the release area.
                first = 0
                for j, (before, after) in enumerate(zip(samples, samples[1:]), 1):
                    along = (after.point-before.point) @ area.axis
                    if (area.at_release(after.point) and
                            along <= max(1, before.radius_px*.2)*(after.frame-before.frame)):
                        first = j
                flight = samples[first:]
                motion_supported = self.motion_at >= flight[0].frame - self.fps * .35
                if (len(flight) >= 3
                        and self._verified_departure(flight, area, motion_supported)):
                    if self.segmenter.has_incoming_release_track(flight) or self._preceded_by_rebound(samples):
                        self.release_rejections.append({
                            "frame": flight[0].frame,
                            "reason": "Ball already bounced before the apparent release",
                        })
                        self.segmenter.reset()
                        samples = []
                        self.rearm_at = index + round(self.fps * .65)
                    else:
                        self.segmenter.start_at_departure(flight[0].frame)
                        samples = flight
                        self.release_confirmed = True
                        self.release_verified_frame = index
                        self.release_diagnostics["verified_departures"] += 1
                elif progress < -area.radius*.25 or index-samples[0].frame > self.fps*.65:
                    self.release_diagnostics["departure_rejected"] += 1
                    self.segmenter.reset()
            if self.release_confirmed:
                latest = samples[-1]
                outside = not area.in_flight(latest.point) or (
                    latest.frame != index and predicted is not None and not area.in_flight(predicted))
                timed_out = index-samples[0].frame >= self.fps*1.8
                contact_frame = None
                if len(samples) >= 7 and samples[-1].frame == index:
                    evidence = {}
                    rebound, reason = detect_first_bounce(samples, self.settings, fps=self.fps, candidate_evidence=evidence)
                    if (rebound is None and self.settings.bounce_engine == "v3"
                            and reason == "A gap in the approach or rebound could hide the first contact"):
                        rebound = detect_local_contact(samples, self.fps, evidence.get("candidate"))
                    if rebound:
                        contact_frame = rebound.frame
                if outside or timed_out or (contact_frame is not None and index >= contact_frame + 4):
                    reason = ("left_flight_region" if outside else "flight_timeout" if timed_out
                              else "contact_evidence_window")
                    event = self.segmenter.finish(reason)
        if not self.segmenter.tracking:
            if not self.release_confirmed and len(prior) == 1 and event is None:
                # A lone proposal failed to establish departure. Briefly check
                # the original image scale before acquiring another seed.
                self.release_retry_until = index + self.settings.max_missed + 1
            if self.release_confirmed:
                self.rearm_at = index + round(self.fps*.65)
            self.release_confirmed = False
        samples = self.segmenter.samples
        latest = samples[-1] if samples and samples[-1].frame == self.frame_index else None
        if latest is not None:
            x, y, w, h = latest.x, latest.y, latest.width, latest.height
            self.last_ball = {
                "detected": latest.conf is not None,
                "conf": round(float(latest.conf), 3) if latest.conf is not None else None,
                "box": [round(v, 1) for v in (x-w/2, y-h/2, x+w/2, y+h/2)],
                "count": len(detections),
                "frame": self.frame_index,
            }
        else:
            self.last_ball = {"detected": False, "conf": 0.0, "box": None, "count": 0,
                              "frame": self.frame_index}

        if not self.segmenter.tracking and event is None:
            self.line_offsets.clear()
            self.evidence_frames.clear()
        if (self.segmenter.tracking or event is not None) and len(self.evidence_frames) < 252:
            scale = min(1.0, 640 / frame.shape[1])
            small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            self.evidence_frames[self.frame_index] = (encode_jpeg(small), scale)
        if self.segmenter.tracking and self.reference_image is not None:
            self.line_offsets[self.frame_index] = self._line_offset(frame)
        if event is not None:
            annotated = self._record_delivery(event, frame)
        else:
            annotated = self.annotate(frame.copy()) if render_preview else frame

        if not self.segmenter.tracking:
            self.frame_times.clear()
        self._last_annotated = annotated
        self._frame_times.append(time.perf_counter() - started)
        if self._frame_times:
            mean = float(np.mean(self._frame_times))
            self.processing_fps = 1.0 / mean if mean > 0 else 0.0
        return annotated

    def _preceded_by_rebound(self, flight):
        """Reject a late-acquired track that continues an earlier measured rebound."""
        if self.reference_image is None:
            return False
        first, following = flight[0], flight[min(3, len(flight)-1)]
        velocity = (following.point - first.point) / (following.frame - first.frame)
        forward = float(velocity @ self.area.axis)
        if forward <= 0:
            return False
        # Probe only when a candidate is about to pass the release gate.
        # An absent or ambiguous detection never proves a preceding rebound.
        points = []
        for frame_index, image in self.release_history:
            age = first.frame - frame_index
            if not 1 <= age <= round(self.fps * .68):
                continue
            expected = first.point - age * velocity
            choices = [
                box for box in self.detectors.ball_detections(image)
                if abs(box.center[0] - expected[0]) <= max(18, abs(velocity[0]) * 2, age * 1.3)
                and abs(box.center[1] - first.y) <= max(80, age * 3.2)
                and .45 * first.height <= box.height <= 2.2 * first.height
            ]
            if len(choices) == 1:
                points.append((frame_index, choices[0].center))
        for left, bottom, right, follow in zip(points, points[1:], points[2:], points[3:]):
            if (bottom[1][1] - left[1][1] < 2 or bottom[1][1] - right[1][1] < 3
                    or right[1][1] - follow[1][1] < 3):
                continue
            max_gap = round(self.fps * .20)

            def follows(a, b):
                gap = b[0] - a[0]
                return (0 < gap <= max_gap
                        and .45 * forward <= (b[1] - a[1]) @ self.area.axis / gap <= 2.0 * forward)

            if not all(follows(a, b) for a, b in ((left, bottom), (bottom, right), (right, follow))):
                continue
            reachable = [follow]
            for point in points:
                if point[0] > follow[0] and any(follows(anchor, point) for anchor in reachable):
                    reachable.append(point)
            if any(follows(anchor, (first.frame, first.point)) for anchor in reachable):
                return True
        return False

    def _verified_departure(self, flight, area, motion_supported: bool) -> bool:
        """Use YOLO measurements, not appearance-only drift, to verify release."""
        measured = [sample for sample in flight if sample.conf is not None]
        if len(measured) < 2:
            return False
        first, last = measured[0], measured[-1]
        advance = float((last.point - first.point) @ area.axis)
        distance = sum(float(np.linalg.norm(b.point - a.point))
                       for a, b in zip(measured, measured[1:]))
        anchored = advance > max(10, first.radius_px * 3)
        independent = (self.detector_first and area.derived and len(measured) >= 3
                       and last.frame - first.frame >= 2)
        if not (anchored and (motion_supported or independent or not self.detector_first)):
            return False
        left_release = (advance > area.radius if area.derived else
                        float((last.point - area.origin) @ area.axis) > area.radius)
        return (left_release
                and advance > max(12, area.radius * .4, first.radius_px * 3)
                and advance > distance * .6
                and area.in_flight(last.point))

    def _release_candidates(self, frame, proposals):
        """Count why ball proposals do or do not seed a delivery track."""
        proposals = list(proposals)
        self.release_diagnostics["proposals"] += len(proposals)
        in_area = [d for d in proposals if self.area.at_release(d.center)]
        self.release_diagnostics["outside_release_gate"] += len(proposals) - len(in_area)
        moving = [d for d in in_area if self.segmenter.moving_release_box(frame, d)]
        self.release_diagnostics["no_local_motion"] += len(in_area) - len(moving)
        self.release_diagnostics["accepted_seeds"] += len(moving)
        return moving

    def begin_window(self):
        self.release_history.clear()
        self.release_verified_frame = None
        self.release_retry_until = -1
        self.segmenter.begin_window()
        self.release_confirmed = False
        self.previous_patch = None
        self.motion_at = -float("inf")
        self.line_offsets.clear()
        self.evidence_frames.clear()
        self.frame_times.clear()

    def _line_offset(self, frame):
        """Register a small translation using independent patches at the pitch line."""
        h, w = frame.shape[:2]
        start, end = np.asarray(self.cal.p1), np.asarray(self.cal.p2)
        def matches(row):
            offsets = []
            for fraction in (0, 0.33, 0.67, 1):
                x, y = map(int, start + fraction * (end - start) + row * self.cal.normal)
                l, r = max(0, x-38), min(w, x+39)
                t, b = max(0, y-38), min(h, y+39)
                if r-l < 40 or b-t < 40:
                    continue
                template = self.reference_image[t:b, l:r]
                if template.std(axis=(0, 1)).mean() < 5:
                    continue
                left, top = max(0, l-30), max(0, t-30)
                region = frame[top:b+30, left:r+30]
                scores = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
                _, peak, _, (dx, dy) = cv2.minMaxLoc(scores)
                offset = np.array([left+dx-l, top+dy-t])
                if peak >= 0.78 and np.linalg.norm(offset) < 27:
                    offsets.append(offset)
            return offsets

        line = matches(0)
        if len(line) >= 3:
            median = np.median(line, axis=0)
            if sum(np.linalg.norm(offset - median) <= 3 for offset in line) >= 3:
                return median
        if not line:
            return None

        # Flanking floor patches can corroborate the line when a player
        # covers part of it in the reference image or current frame.
        flank = matches(-95) + matches(95)
        supported = []
        for anchor in line:
            nearby = [offset for offset in flank if np.linalg.norm(offset-anchor) <= 2]
            if len(nearby) < 2:
                continue
            group = nearby + [offset for offset in line if np.linalg.norm(offset-anchor) <= 2]
            if len(group) >= 4:
                supported.append(np.median(group, axis=0))
        if supported and np.max(np.ptp(supported, axis=0)) <= 2:
            return np.median(supported, axis=0)
        return None

    def finalize(self) -> list[dict]:
        """Flush a delivery that is still in flight at the end of the video."""
        if not self.release_confirmed:
            self.segmenter.reset()
            return self.decisions
        event = self.segmenter.finish("window_end")
        self.release_confirmed = False
        if event is None:
            return self.decisions
        frame = self._last_annotated
        if frame is None:
            frame = np.zeros((16, 16, 3), np.uint8)
        self._last_annotated = self._record_delivery(event, frame.copy())
        return self.decisions

    # --------------------------------------------------------------- decisions
    def _record_delivery(self, event, frame: np.ndarray) -> np.ndarray:
        decision: BounceDecision = judge_first_bounce(
            self.cal, event, self.settings, fps=self.fps, local_contact=self.settings.bounce_engine == "v3"
        )
        aligned = self.cal
        candidate = decision.details.get("candidate") or {}
        index = decision.bounce.frame if decision.bounce else candidate.get("frame")
        registered = False
        if self.reference_image is not None:
            anchor = int(index) if index is not None else event.last_frame - 1
            offsets = [self.line_offsets.get(i) for i in range(anchor-1, anchor+2)]
            if (any(offset is None for offset in offsets) or np.max(np.ptp(offsets, axis=0)) > 3
                    or self.cal.venue_line_confirmed and np.max(np.linalg.norm(offsets, axis=1)) > self.cal.band_px):
                if index is not None:
                    details = {**decision.details, "pitch_status": "unverified", "decision_boundary": "alignment",
                               "pitch_boundary_signed_px": None, "pitch_polygon_at_contact": None,
                               "normalized_pitch_contact": None}
                    decision = BounceDecision("REVIEW", "unknown", "Camera alignment is uncertain around first contact",
                                              "insufficient", bounce=decision.bounce, details=details)
            else:
                # A manually placed line stays fixed. Excessive movement was vetoed above.
                offset = np.zeros(2) if self.cal.venue_line_confirmed else np.median(offsets, axis=0)
                aligned = replace(self.cal, p1=list(self.cal.p1 + offset), p2=list(self.cal.p2 + offset),
                                  pitch=(np.asarray(self.cal.pitch) + offset).tolist() if self.cal.pitch is not None else None,
                                  bowler_reference=list(self.cal.bowler_reference + offset)
                                  if self.cal.bowler_reference is not None else None,
                                  release_point=list(self.cal.release_point + offset)
                                  if self.cal.release_point is not None else None)
                registered = True
                if decision.bounce:
                    decision.bounce.uncertainty_px += 3
                    decision.bounce.extra_uncertainty_px += 3
                    decision = classify_contact(aligned, decision.bounce, decision.details)
                decision.details["middle_line_at_contact"] = [aligned.p1, aligned.p2]
        if decision.bounce:
            fractional_frame = decision.bounce.time_s * self.fps
            frames = [s.frame for s in event.samples]
            times = [self.frame_times.get(f, f/self.fps) for f in frames]
            decision.bounce.time_s = float(np.interp(fractional_frame, frames, times))
        public = self._public_decision(event, decision)
        provisional = decision.outcome == "REVIEW" or not self.cal.verified
        public.update(evidence_outcome=decision.outcome,
                      prediction_basis="unresolved" if provisional else "fitted_contact",
                      prediction_reason=decision.reason,
                      prediction_status="unresolved" if provisional else "verified",
                      prediction_confidence="low" if provisional else decision.evidence_level,
                      prediction_geometry="registered" if registered else "saved_calibration",
                      needs_confirmation=provisional,
                      provisional=provisional,
                      contact_status=("fitted" if decision.bounce else
                                      "weak" if candidate else "unobservable"))
        annotated = self.annotate(frame.copy(), samples=event.samples, decision=public)
        self.decisions.append(public)
        self._last_decision = public
        self._last_decision_at = time.time()

        payload: dict[str, bytes] = {}
        trail = encode_jpeg(annotated, 84)
        if trail:
            payload["trail"] = trail
        zoom = self._zoom_evidence(event, decision)
        if zoom is not None:
            jpeg = encode_jpeg(zoom, 88)
            if jpeg:
                payload["bounce" if decision.bounce else "candidate" if decision.details.get("candidate") else "last_detection"] = jpeg
        strip = self._strip_evidence(event, public)
        self.evidence_frames.clear()
        self.line_offsets.clear()
        if strip is not None:
            jpeg = encode_jpeg(strip, 86)
            if jpeg:
                payload["strip"] = jpeg
        self.decision_images[public["delivery"]] = payload

        self.log(
            f"delivery {public['delivery']}: {public['outcome']} "
            f"({public['prediction_status']}, {public['contact_status']} contact) - {public['reason']}"
        )
        return annotated

    def _public_decision(self, event, decision: BounceDecision) -> dict:
        bounce = decision.bounce
        track_start = (decision.details or {}).get("track_start") or {}
        public = {
            "delivery": event.number,
            "video_filename": self.cal.video,
            "frame_start": event.release_frame,
            "frame_end": event.last_frame,
            "release_verified_frame": self.release_verified_frame,
            "termination_frame": self.frame_index,
            "tracking": event.evidence.get("tracking", {}),
            "track_points": len(event.samples),
            "release_evidence": "Bowler-area activity followed by directed ball departure",
            "track_start_frame": event.release_frame,
            "track_start_point": [
                round(float(event.samples[0].x), 1),
                round(float(event.samples[0].y), 1),
            ] if event.samples else None,
            "track_start_side": track_start.get("side"),
            "mean_conf": round(float(event.mean_conf), 3),
            "frame_rate": round(float(self.fps), 2),
            "confirmed_outcome": None,
            "umpire_confirmation": None,
            **decision.to_dict(),
        }
        public["trajectory"] = [{"frame": s.frame, "time_s": round(self.frame_times.get(s.frame, s.frame/self.fps), 4),
                                 "size": [round(float(s.width), 1), round(float(s.height), 1)],
                                 "box": [round(float(v), 1) for v in
                                         (s.x-s.width/2, s.y-s.height/2, s.x+s.width/2, s.y+s.height/2)],
                                 "center": [round(s.x, 1), round(s.y, 1)], "confidence": round(s.conf, 3) if s.conf is not None else None,
                                 "source": s.source}
                                for s in event.samples]
        public["bounce_time_s"] = (
            round(bounce.time_s, 3) if bounce else None
        )
        if bounce:
            public["contact_evidence_type"] = bounce.evidence_type
            public["bounce_frame"] = int(bounce.frame)
            public["bounce_point"] = [round(float(bounce.point[0]), 1),
                                      round(float(bounce.point[1]), 1)]
            public["side_text"] = (
                "batsman's side of the middle line" if decision.side == "batsman"
                else "bowler's side of the middle line" if decision.side == "bowler"
                else "on the middle line" if decision.side == "on_line"
                else "unknown"
            )
        else:
            public["contact_evidence_type"] = "unconfirmed_candidate" if decision.details.get("candidate") else "none"
            public["bounce_frame"] = None
            public["bounce_point"] = None
            public["side_text"] = "bounce not established"
        return public

    # -------------------------------------------------------------- evidence
    def _zoom_evidence(self, event, decision: BounceDecision) -> Optional[np.ndarray]:
        bounce = decision.bounce
        crops: dict = event.evidence.get("sample_crops") or {}
        if bounce is None or not crops:
            if not crops:
                return None
            crossing = decision.details.get("crossing_verified_frame")
            target = crossing if crossing is not None else (
                decision.details.get("candidate") or {}).get("frame", event.last_frame)
            frame = min(crops, key=lambda f: abs(f - target))
            img = crops[frame][0]
            if img is None:
                return None
            out = cv2.resize(img, (420, 420), interpolation=cv2.INTER_LANCZOS4)
            label = f"Frame {frame} | " + ("airborne crossing" if frame == crossing else
                                           "tracked ball" if frame != target or not decision.details.get("candidate")
                                           else "unconfirmed contact")
            cv2.putText(out, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, WHITE, 1, cv2.LINE_AA)
            return out
        nearest = min(crops, key=lambda f: abs(f - bounce.frame))
        img, x0, y0, scale = crops[nearest]
        if img is None:
            return None
        out = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_LANCZOS4)
        px = int(round((float(bounce.point[0]) - x0) * scale * 2.0))
        py = int(round((float(bounce.point[1]) - y0) * scale * 2.0))
        color = OUTCOME_COLORS.get(decision.outcome, AMBER)
        if nearest == bounce.frame:
            cv2.drawMarker(out, (px, py), color, cv2.MARKER_CROSS, 26, 2, cv2.LINE_AA)
            cv2.circle(out, (px, py), 9, color, 1, cv2.LINE_AA)
        label = (f"First bounce frame {nearest}" if nearest == bounce.frame
                 else f"Frame {nearest} | estimated bounce {bounce.frame}")
        cv2.putText(out, label, (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, label, (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
        return out

    def _strip_evidence(self, event, public) -> Optional[np.ndarray]:
        candidate = public.get("candidate") or {}
        contact = public["bounce_frame"]
        if contact is None:
            contact = public.get("crossing_verified_frame", candidate.get("frame"))
        location = public["bounce_point"] or candidate.get("point")
        available = [i for i in self.evidence_frames if event.release_frame <= i <= event.last_frame]
        if not available:
            return None
        if contact is None:
            chosen = [available[i] for i in np.linspace(0, len(available)-1, min(5, len(available)), dtype=int)]
        else:
            chosen = [i for i in available if abs(i - contact) <= 2]
        samples = {sample.frame: sample for sample in event.samples}
        line = public.get("middle_line_at_contact", [self.cal.p1, self.cal.p2])
        tiles = []
        for index in chosen:
            data, scale = self.evidence_frames[index]
            if data is None:
                continue
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            offset = self.line_offsets.get(index)
            frame_line = [np.asarray(point) + offset for point in (self.cal.p1, self.cal.p2)] if offset is not None else line
            p1, p2 = [tuple(np.rint(np.asarray(point)*scale).astype(int)) for point in frame_line]
            cv2.line(image, p1, p2, WHITE, 2, cv2.LINE_AA)
            polygon = public.get("pitch_polygon_at_contact")
            if offset is not None and self.cal.pitch is not None:
                polygon = np.asarray(self.cal.pitch) + offset
            if polygon is not None:
                cv2.polylines(image, [np.rint(np.asarray(polygon) * scale).astype(np.int32)],
                              True, AMBER, 2, cv2.LINE_AA)
            for frame_index in range(max(event.release_frame + 1, index-15), index+1):
                previous, current = samples.get(frame_index-1), samples.get(frame_index)
                if previous is not None and current is not None:
                    cv2.line(image, tuple(np.rint(previous.point*scale).astype(int)),
                             tuple(np.rint(current.point*scale).astype(int)), CYAN, 2)
            sample = samples.get(index)
            if sample is not None:
                corner = np.array([sample.width, sample.height])/2
                center = tuple(np.rint(sample.point*scale).astype(int))
                if sample.source in {"yolo", "yolo_crop"}:
                    cv2.rectangle(image, tuple(np.rint((sample.point-corner)*scale).astype(int)),
                                  tuple(np.rint((sample.point+corner)*scale).astype(int)), CYAN, 2)
                cv2.circle(image, center, 3, CYAN if sample.source in {"yolo", "yolo_crop"} else AMBER, -1)
            if location is not None and index == contact:
                cv2.drawMarker(image, tuple(np.rint(np.asarray(location)*scale).astype(int)),
                               AMBER, cv2.MARKER_CROSS, 18, 2)
            caption = f"Frame {index} | {self.frame_times.get(index, index / self.fps):.3f} s"
            if index == contact:
                caption += " | estimated contact" if public["bounce_frame"] is not None else " | unconfirmed candidate"
            if sample is not None:
                caption += (f" | YOLO {sample.conf:.2f}" if sample.source in {"yolo", "yolo_crop"}
                            and sample.conf is not None else " | tracked observation")
            cv2.rectangle(image, (0, 0), (image.shape[1], 25), (22, 30, 26), -1)
            cv2.putText(image, caption, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
            tiles.append(image)
        return cv2.vconcat(tiles) if tiles else None

    # ------------------------------------------------------------- annotation
    def annotate(self, frame: np.ndarray, samples=None,
                 decision: Optional[dict] = None) -> np.ndarray:
        self.cal.draw(frame)
        if self.last_ball and self.last_ball["box"]:
            x1, y1, x2, y2 = map(int, self.last_ball["box"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), CYAN, 2)
        if samples is None:
            samples = self.segmenter.samples
        if samples:
            points = np.array([[s.x, s.y] for s in samples], dtype=np.int32)
            if len(points) > 1:
                cv2.polylines(frame, [points.reshape(-1, 1, 2)], False, CYAN, 2, cv2.LINE_AA)
            for sample in samples[-3:]:
                cv2.circle(frame, (int(sample.x), int(sample.y)), 4, CYAN, -1, cv2.LINE_AA)

        if decision is None and self._last_decision is not None and time.time() - self._last_decision_at < 6.0:
            decision = self._last_decision
        if decision is not None:
            self._draw_bounce_marker(frame, decision)
        self._draw_hud(frame, decision)
        return frame

    def _draw_bounce_marker(self, frame: np.ndarray, decision: dict) -> None:
        candidate = decision.get("candidate") or {}
        point = decision.get("bounce_point") or candidate.get("point")
        if not point:
            return
        color = AMBER if decision.get("provisional") else OUTCOME_COLORS.get(decision["outcome"], AMBER)
        px, py = int(point[0]), int(point[1])
        cv2.drawMarker(frame, (px, py), color, cv2.MARKER_CROSS, 26, 2, cv2.LINE_AA)
        cv2.circle(frame, (px, py), 9, color, 1, cv2.LINE_AA)
        signed = decision.get("signed_px")
        label = "Fitted 1st contact" if decision.get("bounce_point") else "Unconfirmed candidate"
        if signed is not None:
            label += f"  {decision['side']} ({abs(float(signed)):.0f} px)"
        cv2.putText(frame, label, (px + 14, py - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, label, (px + 14, py - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)

    def _draw_hud(self, frame: np.ndarray, decision: Optional[dict]) -> None:
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, int(h * 0.10)), (14, 16, 20), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        f = max(0.5, w / 2600.0)
        cv2.putText(frame, "SMART TURF UMPIRE  -  first-bounce rule", (16, int(h * 0.045)),
                    cv2.FONT_HERSHEY_SIMPLEX, f * 0.9, WHITE, 2, cv2.LINE_AA)
        ball = self.last_ball or {}
        info = (f"frame {self.frame_index}  |  {self.processing_fps:4.1f} fps  |  "
                f"ball {'%.2f' % ball['conf'] if ball.get('detected') else '--'}  |  "
                f"track {self.segmenter.sample_count} pts  |  deliveries {len(self.decisions)}")
        cv2.putText(frame, info, (16, int(h * 0.082)), cv2.FONT_HERSHEY_SIMPLEX, f * 0.62,
                    (205, 205, 205), 1, cv2.LINE_AA)
        if not self.cal.verified:
            text = "CALIBRATION UNVERIFIED"
            tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, f * 0.62, 2)[0][0]
            cv2.putText(frame, text, (w - tw - 18, int(h * 0.045)), cv2.FONT_HERSHEY_SIMPLEX,
                        f * 0.62, AMBER, 2, cv2.LINE_AA)

        if decision is not None:
            color = AMBER if decision.get("provisional") else OUTCOME_COLORS.get(decision["outcome"], AMBER)
            text = f"#{decision['delivery']}  {decision['outcome_label'].upper()}"
            if decision.get("provisional"):
                text += "  |  PROVISIONAL"
            cv2.putText(frame, text, (16, int(h * 0.155)), cv2.FONT_HERSHEY_SIMPLEX,
                        f * 1.35, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(frame, text, (16, int(h * 0.155)), cv2.FONT_HERSHEY_SIMPLEX,
                        f * 1.35, color, 2, cv2.LINE_AA)

    # ------------------------------------------------------------------ state
    def latest_image(self) -> Optional[np.ndarray]:
        return self._last_annotated

    def state(self) -> dict:
        return {
            "frames": self.frame_index,
            "processing_fps": round(self.processing_fps, 1),
            "tracking": self.segmenter.tracking,
            "track_points": self.segmenter.sample_count,
            "ball": self.last_ball,
            "deliveries": [self._public_state(d) for d in self.decisions][::-1],
            "delivery_count": len(self.decisions),
            "release_rejections": self.release_rejections,
            "release_diagnostics": dict(self.release_diagnostics),
        }

    def _public_state(self, decision: dict) -> dict:
        keys = (
            "candidate", "evidence_outcome", "prediction_confidence", "prediction_basis", "prediction_reason",
            "prediction_status", "prediction_geometry", "contact_status", "video_filename",
            "delivery", "outcome", "outcome_label", "side", "side_text", "reason",
            "evidence_level", "signed_px", "distance_px", "uncertainty_px",
            "bounce_frame", "bounce_time_s", "bounce_point", "contact_evidence_type", "track_points",
            "frame_start", "frame_end", "track_start_side", "needs_confirmation",
            "provisional", "confirmed_outcome", "umpire_confirmation", "mean_conf",
            "tracking", "release_verified_frame", "termination_frame",
            "calibration_band_px", "calibration_verified", "decision_boundary",
            "pitch_status", "pitch_boundary_signed_px", "pitch_uncertainty_px", "pitch_polygon_at_contact",
            "limiting_pitch_clearance_px", "normalized_pitch_contact", "crossing_verified_frame", "bat_reversal_verified_frame",
        )
        data = {k: decision.get(k) for k in keys}
        data["evidence"] = sorted(self.decision_images.get(decision["delivery"], {}).keys())
        bounce = decision.get("bounce") or {}
        data["bounce_score"] = bounce.get("score")
        data["candidates"] = (bounce.get("candidates") or [])[:4]
        return data
