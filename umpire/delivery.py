"""Ball tracking and delivery segmentation.

The segmenter keeps a single ball track alive (one ball in play), drops
static detections, and emits one
``DeliveryEvent`` per delivery when the track is lost.  It also caches a small
crop of the ball at every sample so the first-bounce evidence can be built
later without keeping whole frames in memory.

The active underarm turf rule only needs the ball track, so the segmenter is
driven by a single image-space direction (bowler -> batsman).  The legacy
``FootObserver`` at the bottom of this module belongs to the disabled
front-foot law and is not used by the active pipeline.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Sequence

import cv2
import numpy as np

from .calibration import PitchCalibration
from .detector import Detection
from .settings import UmpireSettings


@dataclass
class BallSample:
    frame: int
    x: float
    y: float
    conf: Optional[float]
    width: float
    height: float
    source: str = ""

    def __post_init__(self) -> None:
        if not self.source:
            self.source = "yolo" if self.conf is not None else "appearance"

    @property
    def point(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=float)

    @property
    def radius_px(self) -> float:
        return max(1.0, max(self.width, self.height) / 2.0)


@dataclass
class DeliveryEvent:
    number: int
    samples: list[BallSample]
    release_frame: int
    last_frame: int
    evidence: dict = field(default_factory=dict)

    @property
    def duration_frames(self) -> int:
        return self.last_frame - self.release_frame

    @property
    def mean_conf(self) -> float:
        scores = [s.conf for s in self.samples if s.conf is not None]
        return float(np.mean(scores)) if scores else 0.0

    @property
    def largest_sample(self) -> BallSample:
        return max(self.samples, key=lambda s: s.width * s.height)

    def to_dict(self) -> dict:
        return {
            "samples": len(self.samples),
            "frame_start": self.release_frame,
            "frame_end": self.last_frame,
            "mean_conf": round(self.mean_conf, 3),
            "trail": [[round(s.x, 1), round(s.y, 1)] for s in self.samples],
        }


class DeliverySegmenter:
    """Constant-velocity ball tracker that groups samples into deliveries."""

    def __init__(
        self,
        settings: UmpireSettings,
        direction: Optional[Sequence[float]] = None,
        calibration: Optional[PitchCalibration] = None,
    ) -> None:
        self.settings = settings
        self.cal = calibration  # legacy only
        if direction is None:
            direction = (0.0, 1.0)
        d = np.asarray(direction, dtype=float).reshape(2)
        n = float(np.linalg.norm(d))
        self.direction = d / n if n > 1e-9 else np.array([0.0, 1.0])
        self._samples: list[BallSample] = []
        self._velocity = np.zeros(2, dtype=float)
        self._accel = np.zeros(2, dtype=float)
        self._missing = 0
        self._count = 0
        self._best_crop: Optional[np.ndarray] = None
        self._best_crop_frame: Optional[int] = None
        self._best_crop_area = 0.0
        self._recent_frames = deque(maxlen=16)
        self._previous_frame = None
        self._appearance = None
        self._appearance_frame = -1
        self._anchor_frame = -1
        self._rejections: dict[str, int] = {}
        self._termination_reason = ""
        self._crops: dict[int, tuple[np.ndarray, int, int, float]] = {}

    # ------------------------------------------------------------------ state
    @property
    def tracking(self) -> bool:
        return bool(self._samples)

    @property
    def sample_count(self) -> int:
        return len(self._samples)

    @property
    def samples(self) -> list[BallSample]:
        return list(self._samples)

    def _record_rejection(self, reason: str) -> None:
        self._rejections[reason] = self._rejections.get(reason, 0) + 1

    def predicted_center(self, frame_idx):
        if not self._samples:
            return None
        last = self._samples[-1]
        dt = max(1, frame_idx - last.frame)
        return last.point + self._velocity * dt + 0.5 * self._accel * dt * min(dt, 4)

    def moving_release_box(self, frame, box):
        """Require motion at the proposed ball as well as activity around the bowler."""
        if self._previous_frame is None:
            return False
        x, y = box.center.astype(int)
        radius = max(2, int(min(box.width, box.height) / 3))
        region = np.s_[max(0, y-radius):y+radius+1, max(0, x-radius):x+radius+1]
        patch = frame[region]
        if not patch.size:
            return False
        change = cv2.absdiff(patch, self._previous_frame[region])
        return np.mean(change.max(axis=2) > 16) >= 0.3

    def reset(self) -> None:
        self._samples = []
        self._velocity = np.zeros(2, dtype=float)
        self._accel = np.zeros(2, dtype=float)
        self._missing = 0
        self._best_crop = None
        self._best_crop_frame = None
        self._best_crop_area = 0.0
        self._crops = {}
        self._appearance = None
        self._appearance_frame = -1
        self._rejections = {}
        self._termination_reason = ""

    def begin_window(self):
        self.reset()
        self._recent_frames.clear()
        self._previous_frame = None

    def start_at_departure(self, frame_index):
        """Exclude samples from preparation while keeping release and flight in order."""
        self._samples = [s for s in self._samples if s.frame >= frame_index]
        self._crops = {i: image for i, image in self._crops.items() if i >= frame_index}
        if self._best_crop_frame is not None and self._best_crop_frame < frame_index:
            self._best_crop = None
            self._best_crop_frame = None
            self._best_crop_area = 0

    # ------------------------------------------------------------------- feed
    def update(self, frame_idx: int, detections: Sequence[Detection],
               frame: Optional[np.ndarray] = None, *, allow_event: bool = True, flight_crop=None) -> Optional[DeliveryEvent]:
        """Feed one frame; returns a finished delivery, if any."""
        event: Optional[DeliveryEvent] = None

        if self._samples:
            predicted = self.predicted_center(frame_idx)
            match, _ = self._nearest(detections, predicted)
            match_source = "yolo"
            if match is None and self._missing >= 2:
                # A rebound can invalidate the forward prediction. Search from
                # the last measurement too, while retaining the appearance gate.
                last = self._samples[-1]
                nearby = [d for d in detections if 0.4 * last.height <= d.height <= 2.5 * last.height]
                match, _ = self._nearest(nearby, last.point)
            if match is None and frame is not None:
                match = self._follow_visible_ball(frame, predicted, frame_idx)
                match_source = "appearance"
            if match is None:
                self._missing += 1
                if self._missing > self.settings.max_missed:
                    if allow_event:
                        event = self._finish(reason="track_lost")
                    else:
                        self.reset()
            else:
                if allow_event and flight_crop is not None:
                    self._recover_missing(frame_idx, match, flight_crop, frame)
                self._update_motion_state(match, frame_idx)
                self._append(match, frame_idx, frame, source=match_source if match.conf is not None else "appearance")
                self._missing = 0
        else:
            match, _ = self._nearest(detections, None)
            if match is not None:
                self._append(match, frame_idx, frame, source="yolo" if match.conf is not None else "appearance")

        if frame is not None:
            self._recent_frames.append((frame_idx, frame))
        self._previous_frame = frame
        return event

    def _update_motion_state(self, match: Detection, frame_idx: int) -> None:
        """Confidence-weighted velocity + bounded smooth acceleration update."""
        last = self._samples[-1]
        dt = max(1, frame_idx - last.frame)
        delta = (match.center - last.point) / dt
        if len(self._samples) >= 3:
            jump = float(np.linalg.norm(delta - self._velocity))
            if jump > max(4.0, last.radius_px * 0.9):
                # Impact or deflection invalidates prior acceleration.
                self._accel = np.zeros(2, dtype=float)
                alpha = 0.75 if match.conf is not None else 0.60
                self._velocity = (1.0 - alpha) * self._velocity + alpha * delta
                return
            if dt <= 3:
                inst_accel = (delta - self._velocity) / dt
                norm_a = float(np.linalg.norm(inst_accel))
                if norm_a > 4.5:
                    inst_accel = inst_accel * (4.5 / norm_a)
                accel_alpha = 0.30 if match.conf is not None else 0.15
                self._accel = (1.0 - accel_alpha) * self._accel + accel_alpha * inst_accel
        alpha = 0.75 if match.conf is not None else 0.55
        self._velocity = (1.0 - alpha) * self._velocity + alpha * delta

    def _follow_visible_ball(self, frame, predicted, index):
        """Bridge short YOLO misses using a moving patch matching the last measured ball."""
        if (
            self._appearance is None
            or self._previous_frame is None
            or index - self._anchor_frame > 20
            or (self._appearance_frame >= 0 and index - self._appearance_frame > 24)
        ):
            return None
        match = self._measure_motion(frame, self._previous_frame, predicted, self._appearance)
        if match is None and np.linalg.norm(self._velocity) >= self._appearance[-1]:
            match = self._measure_motion(frame, self._previous_frame, predicted, self._appearance, join_blur=True)
        return match

    def _recover_missing(self, index, detection, flight_crop, right_frame=None, insert_sorted: bool = False):
        """Use both ends of a gap to search the original frames for visible pixels."""
        if not self._samples or self._appearance is None:
            return
        last = self._samples[-1] if not insert_sorted else next(
            (s for s in reversed(self._samples) if s.frame < index), None
        )
        if last is None:
            return
        gap = index - last.frame
        if gap not in (2, 3, 4, 5, 6):
            return
        frames = dict(self._recent_frames)
        if any(i not in frames for i in range(last.frame, index)):
            return
        direction = (detection.center - last.point) / gap
        diameter = self._appearance[-1]
        speed = float(np.linalg.norm(direction))
        if speed < diameter * 0.35:
            return
        if gap > 3:
            # Longer gaps require pre-gap motion consistency and forbid bridging across a reversal.
            vel_speed = float(np.linalg.norm(self._velocity))
            if len(self._samples) < 2 or vel_speed < 3.0 or float(direction @ self._velocity) <= 0:
                self._record_rejection("long_gap_direction_mismatch")
                return
        unit_dir = direction / max(speed, 1e-6)
        perp_dir = np.array([-unit_dir[1], unit_dir[0]], dtype=float)
        recovered = []
        for i in range(last.frame + 1, index):
            guess = last.point + direction * (i - last.frame)
            radius = max(26, int(2 * diameter + speed * 0.6))
            prev_pt = recovered[-1][1].center if recovered else last.point
            match = self._measure_motion(
                frames[i], frames[i - 1], guess, self._appearance, radius,
                prev_point=prev_pt, velocity=direction,
            )
            source = "appearance"
            tolerance = max(diameter * (0.9 if gap > 3 else 1.0), speed * (0.45 if gap > 3 else 0.55))
            if match is not None:
                axial_err = abs(float((match.center - guess) @ unit_dir))
                perp_err = abs(float((match.center - guess) @ perp_dir))
                if axial_err > tolerance or perp_err > max(diameter * 1.1, speed * 0.5):
                    match = None
            if match is None and flight_crop is not None:
                match = self._recover_crop(frames[i], frames[i - 1], guess, radius, flight_crop,
                                           last, detection, diameter, tolerance)
                source = "yolo_crop"
            if match is None and gap <= 4 and right_frame is not None:
                match = self._bracket_patch(frames[i], frames[last.frame], right_frame,
                                            last, detection, guess, tolerance, step=direction)
                source = "bracket"
            if match is None:
                self._record_rejection(f"gap_{gap - 1}_unrecovered")
                return
            if float((match.center - prev_pt) @ direction) <= 0 or float((detection.center - match.center) @ direction) <= 0:
                self._record_rejection("gap_non_monotonic")
                return
            recovered.append((i, match, source))
        for i, match, source in recovered:
            self._append(match, i, frames[i], source=source)
        if insert_sorted and recovered:
            self._samples.sort(key=lambda s: s.frame)

    def recover_recent_gaps(self, flight_crop=None, right_frame: Optional[np.ndarray] = None) -> None:
        """Attempt gap recovery over recent frames once departure is confirmed."""
        if len(self._samples) < 2 or self._appearance is None:
            return
        frames = dict(self._recent_frames)
        pairs = [(a, b) for a, b in zip(self._samples, self._samples[1:]) if 2 <= (b.frame - a.frame) <= 6]
        for a, b in pairs:
            end_frame = right_frame if b.frame not in frames and b.frame == self._samples[-1].frame else frames.get(b.frame)
            det = Detection(b.x - b.width / 2.0, b.y - b.height / 2.0,
                            b.x + b.width / 2.0, b.y + b.height / 2.0, b.conf)
            self._recover_missing(b.frame, det, flight_crop, end_frame, insert_sorted=True)

    def has_incoming_release_track(self, flight) -> bool:
        """Check whether a rising release seed is the rebound of an incoming ball."""
        if len(flight) < 4:
            return False
        first, after = flight[0], flight[3]
        if after.frame != first.frame + 3:
            return False
        step = (after.point - first.point) / 3
        size = min(first.height, after.height)
        speed = float(step @ self.direction)
        if speed <= size * .5 or step[1] >= -size * .2:
            return False
        frames = dict(self._recent_frames)
        if any(i not in frames for i in (*range(first.frame - 3, first.frame + 1), after.frame)):
            return False
        end = Detection(after.x - after.width / 2, after.y - after.height / 2,
                        after.x + after.width / 2, after.y + after.height / 2, after.conf)
        points = []
        for i in range(first.frame - 3, first.frame):
            guess = first.point - (first.frame - i) * step
            guess[1] = first.y - abs(step[1]) * (first.frame - i)
            box = self._bracket_patch(frames[i], frames[first.frame], frames[after.frame],
                                      first, end, guess, max(size, speed * 1.25), step=step)
            if box is None:
                return False
            points.append(box.center)
        points.append(first.point)
        advances = np.diff(points, axis=0)
        return bool(np.all((advances @ self.direction >= .45 * speed) &
                           (advances @ self.direction <= 2 * speed)) and
                    np.all(advances[:, 1] >= size * .18))

    @staticmethod
    def _bracket_patch(frame, before, after, left, right, guess, tolerance, *, step=None):
        """Measure a moving patch with color support from both observed endpoints."""
        size = min(left.width, left.height, right.width, right.height)
        radius = int(np.ceil(tolerance + 2 * size))
        x, y = guess.astype(int)
        x0, y0 = max(0, x - radius), max(0, y - radius)
        region = np.s_[y0:y + radius + 1, x0:x + radius + 1]
        patch = frame[region]
        if not patch.size:
            return None
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).astype(float)
        mask = np.ones(patch.shape[:2], dtype=bool)
        for source, center in ((before, left.point), (after, right.center)):
            cx, cy = center.astype(int)
            core = source[max(0, cy - 2):cy + 3, max(0, cx - 2):cx + 3]
            if not core.size:
                return None
            hue, saturation, value = np.median(cv2.cvtColor(core, cv2.COLOR_BGR2HSV), axis=(0, 1))
            if saturation < 65 or value < 85:
                return None
            delta = abs(hsv[:, :, 0] - hue)
            motion = cv2.absdiff(patch, source[region]).max(axis=2)
            mask &= ((np.minimum(delta, 180 - delta) < 10)
                     & (hsv[:, :, 1] > 0.55 * saturation)
                     & (hsv[:, :, 2] > 0.65 * value) & (motion > 18))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'))
        matches = []
        for label, (col, row, width, height, area) in enumerate(stats[1:], 1):
            if not (0.35 * size <= min(width, height) and area >= max(5, 0.3 * width * height)):
                continue
            if max(width, height) > 3 * size:
                # A blurred ball can sweep the length of its frame-to-frame step.
                # Permit that extra extent only along the measured direction.
                if step is None or np.linalg.norm(step) < size:
                    continue
                speed = np.linalg.norm(step)
                axis = step / speed
                rows, cols = np.nonzero(labels[row:row+height, col:col+width] == label)
                pixels = np.column_stack((cols, rows))
                along = np.ptp(pixels @ axis)
                across = np.ptp(pixels @ np.array([-axis[1], axis[0]]))
                if along <= across or along > speed + size or across > 2 * size:
                    continue
            box = Detection(x0 + col, y0 + row, x0 + col + width, y0 + row + height, None)
            if np.linalg.norm(box.center - guess) <= tolerance:
                matches.append(box)
        return matches[0] if len(matches) == 1 else None

    def _recover_crop(self, frame, previous, guess, radius, flight_crop, left, right, diameter, tolerance):
        """The local detector returns source-image boxes; require matching moving pixels."""
        hue, saturation, value, _ = self._appearance
        sizes = [min(left.width, left.height), min(right.width, right.height), diameter]
        expected_size = float(np.median(sizes))
        accepted = []
        for box in flight_crop(frame, guess, max(64, radius)):
            if box.conf is None or np.linalg.norm(box.center - guess) > tolerance:
                continue
            if not 0.5 * expected_size <= min(box.width, box.height) <= 2 * expected_size:
                continue
            x, y = box.center.astype(int)
            r = max(2, int(min(box.width, box.height) * 0.35))
            region = np.s_[max(0,y-r):y+r+1, max(0,x-r):x+r+1]
            patch = frame[region]
            if not patch.size:
                continue
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).astype(float)
            diff = abs(hsv[:,:,0] - hue)
            motion = cv2.absdiff(patch, previous[region]).max(axis=2)
            support = ((np.minimum(diff, 180-diff) < 11) & (motion > 15)
                       & (hsv[:,:,1] > max(55, saturation*.48))
                       & (hsv[:,:,2] > max(78, value*.57)))
            if support.mean() >= 0.30:
                accepted.append(box)
        return accepted[0] if len(accepted) == 1 else None

    def _measure_motion(self, frame, previous, predicted, appearance, radius=None,
                        prev_point: Optional[np.ndarray] = None,
                        velocity: Optional[np.ndarray] = None, *, join_blur: bool = False):
        hue, saturation, value, diameter = appearance
        vel = self._velocity if velocity is None else np.asarray(velocity, dtype=float)
        speed = float(np.linalg.norm(vel))
        if radius is None:
            radius = int(min(self.settings.gate_px, max(48, 4 * diameter, 1.4 * speed)))
        cx, cy = map(int, predicted)
        x, y = max(0, cx-radius), max(0, cy-radius)
        right, bottom = min(frame.shape[1], cx+radius), min(frame.shape[0], cy+radius)
        if right <= x or bottom <= y:
            return None
        roi = frame[y:bottom, x:right]
        prev_roi = previous[y:bottom, x:right]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV).astype(float)
        delta = abs(hsv[:, :, 0] - hue)
        s_floor = max(55.0, 0.48 * saturation)
        v_floor = max(78.0, 0.57 * value)
        color_mask = (np.minimum(delta, 180.0 - delta) < 11.0) & (hsv[:, :, 1] > s_floor) & (hsv[:, :, 2] > v_floor)
        motion = cv2.absdiff(prev_roi, roi).max(axis=2)
        raw_mask = (color_mask & (motion > 15)).astype("uint8")
        # Bridge 1-2 px compression/blur splits in a fast ball streak.
        mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        # A blurred ball can have separate colored scanlines. Join nearby
        # vertical fragments and still require measured support in each box.
        if join_blur:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 1), np.uint8))
        prev_color_mask = None
        if speed >= 4.0 and raw_mask.any():
            prev_hsv = cv2.cvtColor(prev_roi, cv2.COLOR_BGR2HSV).astype(float)
            prev_delta = abs(prev_hsv[:, :, 0] - hue)
            prev_color_mask = (
                (np.minimum(prev_delta, 180.0 - prev_delta) < 11.0)
                & (prev_hsv[:, :, 1] > s_floor)
                & (prev_hsv[:, :, 2] > v_floor)
            )
        _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        anchor_pt = self._samples[-1].point if prev_point is None else np.asarray(prev_point, dtype=float)
        matches = []
        for (l, t, w, h, area), center in zip(stats[1:], centers[1:]):
            if join_blur and np.count_nonzero(raw_mask[t:t+h, l:l+w]) < max(6, 0.07 * diameter**2):
                continue
            if not (max(6, 0.07 * diameter**2) <= area <= max(4.5 * diameter**2, 1.6 * diameter * speed)
                    and max(3.0, 0.20 * diameter) <= max(w, h) <= max(4.0 * diameter, 1.6 * speed)):
                continue
            if diameter >= 10.0 and min(w, h) < max(2.0, 0.16 * diameter):
                continue
            point = center + [x, y]
            movement = point - anchor_pt
            dist_prev = float(np.linalg.norm(movement))
            if speed >= 4.0:
                if dist_prev < max(2.5, 0.25 * min(speed, diameter)):
                    self._record_rejection("vacated_footprint")
                    continue
                if prev_color_mask is not None and dist_prev < max(0.65 * diameter, 0.45 * speed):
                    sl = np.s_[t:t + h, l:l + w]
                    if int(prev_color_mask[sl].sum()) > int(color_mask[sl].sum()) * 1.15:
                        self._record_rejection("vacated_footprint")
                        continue
                # A bounce changes the vertical component abruptly. A patch that
                # stalls or jumps backwards horizontally belongs to different motion.
                if abs(vel[0]) > 0.45 * speed:
                    signed_dx = float(movement[0] * np.sign(vel[0]))
                    if signed_dx < max(1.5, 0.25 * abs(vel[0])):
                        self._record_rejection("backward_motion")
                        continue
                if float(movement @ (vel / speed)) < -max(4.0, 0.35 * diameter):
                    self._record_rejection("reverse_motion")
                    continue
            distance = float(np.linalg.norm(point - predicted))
            if distance <= radius * 0.8:
                matches.append((distance, Detection(x+l, y+t, x+l+w, y+t+h, None)))
        matches.sort(key=lambda m: m[0])
        if not matches:
            return None
        if len(matches) > 1 and matches[1][0] - matches[0][0] < max(4.0, 0.8 * diameter):
            self._record_rejection("ambiguous_motion_candidates")
            return None
        return matches[0][1]

    def _nearest(self, detections: Sequence[Detection],
                 predicted: Optional[np.ndarray]) -> tuple[Optional[Detection], float]:
        if not detections:
            return None, math.inf
        if predicted is None:
            return detections[0], 0.0
        last = self._samples[-1]
        anchor = next((s for s in reversed(self._samples) if s.conf is not None), last)
        diameter = max(4, min(anchor.width, anchor.height))
        speed = float(np.linalg.norm(self._velocity))
        # A weak, off-size box should not divert the prediction before motion
        # recovery gets to inspect the local image evidence.
        gate = min(self.settings.gate_px, max(22, diameter*2.1, speed*1.5) * (1 + .4*self._missing))
        best, best_dist = None, math.inf
        for det in detections:
            if not 0.42*diameter <= min(det.width, det.height) <= 2.6*diameter:
                continue
            dist = float(np.linalg.norm(det.center - predicted))
            if dist < best_dist:
                best, best_dist = det, dist
        if best_dist <= gate:
            return best, best_dist
        return None, best_dist

    def _append(self, det: Detection, frame_idx: int, frame: Optional[np.ndarray],
                source: Optional[str] = None) -> None:
        if len(self._samples) >= 240:
            return  # Preserve the approach and first impact on long tracks.
        if det.conf is not None and frame is not None:
            self._anchor_frame = frame_idx
            x, y = map(int, det.center)
            r = max(2, int(min(det.width, det.height) * 0.3))
            patch = frame[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
            if patch.size:
                hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3)
                colored = hsv[(hsv[:, 1] > 65) & (hsv[:, 2] > 85)]
                det_diam = max(3.0, min(det.width, det.height))
                if len(colored) >= len(hsv) / 3:
                    self._appearance = (*np.median(colored, axis=0), det_diam)
                    self._appearance_frame = frame_idx
                elif self._appearance is not None:
                    # Keep prior valid appearance across brief motion-blurred detections.
                    h0, s0, v0, d0 = self._appearance
                    if 0.5 * d0 <= det_diam <= 2.0 * d0:
                        self._appearance = (h0, s0, v0, 0.7 * d0 + 0.3 * det_diam)
        sample_source = source or ("yolo" if det.conf is not None else "appearance")
        self._samples.append(
            BallSample(frame_idx, float(det.center[0]), float(det.center[1]), det.conf,
                       det.width, det.height, source=sample_source)
        )
        # Keep one small ball crop as evidence: the largest (closest) sample.
        if frame is not None:
            meta = self._crop(frame, det, pad=5.0, max_side=240)
            if meta is not None:
                crop, x0, y0, scale = meta
                self._crops[frame_idx] = (crop, x0, y0, scale)
                if det.area > self._best_crop_area:
                    self._best_crop = crop
                    self._best_crop_frame = frame_idx
                    self._best_crop_area = det.area

    @staticmethod
    def _crop(
        frame: np.ndarray,
        det: Detection,
        pad: float = 3.0,
        max_side: int = 0,
    ) -> Optional[tuple[np.ndarray, int, int, float]]:
        """A padded crop around the ball, optionally downscaled.

        Returns ``(image, x_offset, y_offset, scale)`` so an image-space point
        can be mapped into the crop later (used by the bounce evidence).
        """
        h, w = frame.shape[:2]
        x1 = max(0, int(det.x1 - det.width * pad))
        y1 = max(0, int(det.y1 - det.height * pad))
        x2 = min(w, int(det.x2 + det.width * pad))
        y2 = min(h, int(det.y2 + det.height * pad))
        if x2 - x1 < 4 or y2 - y1 < 4:
            return None
        crop = frame[y1:y2, x1:x2].copy()
        scale = 1.0
        if max_side and max(crop.shape[:2]) > max_side:
            scale = max_side / float(max(crop.shape[:2]))
            crop = cv2.resize(crop, (max(1, int(round(crop.shape[1] * scale))),
                                     max(1, int(round(crop.shape[0] * scale)))),
                              interpolation=cv2.INTER_AREA)
        return crop, x1, y1, float(scale)

    # ----------------------------------------------------------------- finish
    def finish(self, reason: str = "completed") -> Optional[DeliveryEvent]:
        return self._finish(reason=reason)

    def _finish(self, reason: str = "completed") -> Optional[DeliveryEvent]:
        samples = self._samples
        crop, crop_frame = self._best_crop, self._best_crop_frame
        crop_area = self._best_crop_area
        crops = self._crops
        rejections = dict(self._rejections)
        self.reset()
        if len(samples) < self.settings.min_hits:
            return None
        scores = [s.conf for s in samples if s.conf is not None]
        if not scores or np.mean(scores) < self.settings.min_track_conf:
            return None
        displacement = float(np.linalg.norm(samples[-1].point - samples[0].point))
        if displacement < self.settings.min_displacement_px:
            return None  # a ball lying on the ground / a static false positive
        if self._progress(samples) < self.settings.min_progress_px:
            return None  # Too little movement across the pitch axis.

        missing_frames = [
            f for a, b in zip(samples, samples[1:]) for f in range(a.frame + 1, b.frame)
        ]
        span = max(1, samples[-1].frame - samples[0].frame + 1)
        tracking_meta = {
            "observed_yolo": sum(1 for s in samples if s.source == "yolo"),
            "recovered_crop": sum(1 for s in samples if s.source == "yolo_crop"),
            "recovered_appearance": sum(1 for s in samples if s.source == "appearance"),
            "recovered_bracket": sum(1 for s in samples if s.source == "bracket"),
            "missing_frames": missing_frames,
            "missing_count": len(missing_frames),
            "continuity_ratio": round(len(samples) / float(span), 3),
            "rejections": rejections,
            "termination_reason": reason,
        }

        self._count += 1
        evidence = {}
        if crop is not None:
            evidence["ball_crop"] = crop
            evidence["ball_crop_frame"] = crop_frame
        evidence["ball_crop_area"] = crop_area
        evidence["sample_crops"] = crops
        evidence["tracking"] = tracking_meta
        evidence["termination_reason"] = reason
        return DeliveryEvent(
            number=self._count,
            samples=samples,
            release_frame=samples[0].frame,
            last_frame=samples[-1].frame,
            evidence=evidence,
        )

    def _progress(self, samples: Sequence[BallSample]) -> float:
        """How far the ball travelled towards the batsman, in pixels.

        ``direction`` is the bowler -> batsman image direction (the middle
        line's normal).  Its calibrated sign rejects reverse motion
        that stays near the same pitch depth.
        """
        delta = samples[-1].point - samples[0].point
        return float(delta @ self.direction)


@dataclass
class FootRecord:
    frame: int
    person: Detection
    foot_px: Optional[np.ndarray]
    distance_cm: Optional[float]
    uncertainty_cm: Optional[float]
    available: bool
    reason: str
    shoe_pixels: int = 0
    crop: Optional[np.ndarray] = None

    def to_dict(self) -> dict:
        return {
            "frame": self.frame,
            "available": self.available,
            "reason": self.reason,
            "foot_px": [round(float(v), 1) for v in self.foot_px] if self.foot_px is not None else None,
            "distance_cm": None if self.distance_cm is None else round(self.distance_cm, 1),
            "uncertainty_cm": None if self.uncertainty_cm is None else round(self.uncertainty_cm, 1),
            "person_box": [round(v, 1) for v in self.person.box],
        }


class FootObserver:
    """Measures the grounded shoe position of the player at the bowler's crease."""

    def __init__(self, calibration: PitchCalibration, settings: UmpireSettings) -> None:
        self.cal = calibration
        self.settings = settings
        self.records: deque[FootRecord] = deque(maxlen=180)

    @property
    def enabled(self) -> bool:
        return self.cal.foot_check_available

    def observe(self, frame: np.ndarray, frame_idx: int,
                persons: Sequence[Detection]) -> Optional[FootRecord]:
        if not self.enabled or not persons:
            return None
        assert self.cal.bowler is not None
        crease = self.cal.bowler
        gate = self.settings.bowler_gate_px
        x_lo = min(crease.off_side[0], crease.leg_side[0]) - 0.45 * crease.length_px
        x_hi = max(crease.off_side[0], crease.leg_side[0]) + 0.45 * crease.length_px

        candidates = []
        for person in persons:
            if person.height < 40:
                continue
            point = person.bottom_center
            if not (x_lo <= point[0] <= x_hi):
                continue
            dist = abs(self.cal.bowler_side_of_batter_crease(point))
            # The player's feet must be near the crease plane (either side).
            if dist > gate:
                continue
            candidates.append((dist, person))

        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0])
        dist, person = candidates[0]

        ambiguous = len(candidates) > 1 and candidates[1][0] < dist * 1.25 + 10
        if ambiguous:
            record = FootRecord(
                frame=frame_idx, person=person, foot_px=None, distance_cm=None,
                uncertainty_cm=None, available=False,
                reason="multiple people near the bowler's crease",
                crop=self._crop(frame, person),
            )
            self.records.append(record)
            return record

        foot_px, shoe_pixels, extent_px, grounded = self._shoe_point(frame, person)
        if foot_px is None or not grounded:
            record = FootRecord(
                frame=frame_idx, person=person, foot_px=foot_px, distance_cm=None,
                uncertainty_cm=None, available=False,
                reason="front foot not visible on the ground",
                shoe_pixels=shoe_pixels, crop=self._crop(frame, person),
            )
            self.records.append(record)
            return record

        distance_cm, cm_per_px = self.cal.foot_distance_cm(foot_px)
        uncertainty_px = max(2.5, 0.30 * extent_px + 1.5)
        if shoe_pixels < 2 * self.settings.min_shoe_pixels:
            uncertainty_px += 2.5
        record = FootRecord(
            frame=frame_idx, person=person, foot_px=foot_px,
            distance_cm=distance_cm, uncertainty_cm=uncertainty_px * cm_per_px,
            available=True, reason="grounded shoe measured",
            shoe_pixels=shoe_pixels, crop=self._crop(frame, person),
        )
        self.records.append(record)
        return record

    # ------------------------------------------------------------- measuring
    def _shoe_point(self, frame: np.ndarray, person: Detection
                    ) -> tuple[Optional[np.ndarray], int, float, bool]:
        """Bottom-most non-turf pixels at the player's feet.

        Returns ``(foot_point, pixel_count, extent_px, grounded)``.  The foot
        point is the most advanced (batter-side) pixel of the grounded shoe
        band, which is the point the front-foot law cares about.
        """
        h, w = frame.shape[:2]
        x1 = max(0, int(person.x1))
        x2 = min(w, int(person.x2))
        y2 = min(h, int(person.y2))
        band = max(6, int(person.height * self.settings.shoe_band_frac))
        y1 = max(0, y2 - band)
        if x2 - x1 < 6 or y2 - y1 < 4:
            return None, 0, 0.0, False

        roi = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        turf = (hue >= 30) & (hue <= 95) & (sat >= 60)
        mat = ((hue <= 12) | (hue >= 168)) & (sat >= 70) & (val >= 45)
        shoe = (~turf) & (~mat)
        # Ignore the flat, uniform band that is just unlit ground.
        shoe &= (sat >= 25) | (val <= 105)
        count = int(shoe.sum())
        if count == 0:
            return None, 0, 0.0, False

        # Each shoe is its own blob: measuring the whole band would merge both
        # feet and inflate the uncertainty of the front foot.
        total, labels, stats, _ = cv2.connectedComponentsWithStats(shoe.astype(np.uint8), 8, cv2.CV_32S)
        comps = []
        for label in range(1, total):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < self.settings.min_shoe_pixels:
                continue
            ys, xs = np.where(labels == label)
            if len(ys) == 0:
                continue
            low = int(ys.max())
            row_cols = xs[ys == low]
            if len(row_cols) == 0:
                continue
            front_col = int(min(row_cols, key=lambda c: self.cal.bowler_side_of_batter_crease(
                np.array([x1 + float(c), y1 + float(low)]))))
            front_dist = self.cal.bowler_side_of_batter_crease(np.array([x1 + float(front_col), y1 + float(low)]))
            comps.append((low, front_dist, front_col, float(xs.max() - xs.min() + 1), area))
        if not comps:
            return None, 0, 0.0, False

        lowest = max(c[0] for c in comps)
        grounded = lowest >= (roi.shape[0] - 1 - max(2, band // 3))
        # Prefer the blob that reaches the ground; among those, the front shoe.
        grounded_comps = [c for c in comps if c[0] >= lowest - 3] or comps
        low, _, front_col, extent, area = min(grounded_comps, key=lambda c: c[1])
        foot = np.array([x1 + float(front_col), y1 + float(low)], dtype=float)
        return foot, int(area), float(extent), bool(grounded)

    @staticmethod
    def _crop(frame: np.ndarray, person: Detection) -> Optional[np.ndarray]:
        h, w = frame.shape[:2]
        x1 = max(0, int(person.x1 - 0.05 * person.width))
        y1 = max(0, int(person.y2 - 0.30 * person.height))
        x2 = min(w, int(person.x2 + 0.05 * person.width))
        y2 = min(h, int(person.y2 + 0.06 * person.height))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        return frame[y1:y2, x1:x2].copy()

    def nearest(self, frame_idx: int, window: int) -> Optional[FootRecord]:
        """The record closest to ``frame_idx`` within ``window`` frames."""
        best, best_dt = None, window + 1
        for record in self.records:
            dt = abs(record.frame - frame_idx)
            if dt < best_dt:
                best, best_dt = record, dt
        return best
