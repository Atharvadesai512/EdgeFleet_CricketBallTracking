"""Bowling activity and delivery geometry for one calibrated camera view."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


class ReleaseArea:
    def __init__(self, cal, width, height):
        if cal.release_point is None:
            raise ValueError("Mark the bowler's release position in the calibration frame first")
        self.origin = np.asarray(cal.release_point, dtype=float)
        middle = (np.asarray(cal.p1) + cal.p2) / 2
        vector = middle - self.origin
        self.length = float(np.linalg.norm(vector))
        if self.length < 10 or cal.side_of(self.origin) != "bowler":
            raise ValueError("Choose a release position clearly on the bowler side")
        self.axis = vector / self.length
        self.end = (float((np.asarray(cal.batsman_point) - self.origin) @ self.axis)
                    if cal.batsman_point is not None else 2.25 * self.length)
        self.normal = np.array([-self.axis[1], self.axis[0]])
        self.radius = max(16, min(0.12 * width, 0.27 * self.length))
        self.width, self.height = width, height
        self.derived = cal.pitch is not None and np.allclose(self.origin, np.mean(cal.pitch[:2], axis=0))
        # A calibrated pitch gives a much better lateral gate than the old
        # middle-line-sized band.  The latter included nearby fielders in
        # wide views and let their clothing become false ball tracks.
        self.half_width = max(cal.length_px * 0.8, height * 0.17)
        if cal.pitch is not None:
            bowler_corners = [np.asarray(corner, dtype=float) for corner in cal.pitch
                              if cal.side_of(corner) == "bowler"]
            if len(bowler_corners) == 2:
                end_width = float(np.linalg.norm(bowler_corners[1] - bowler_corners[0]))
                if end_width >= 12:
                    self.half_width = max(24.0, end_width * 0.65)
        self.runup = min(width * .48, 1.25 * self.length) if self.derived else self.radius
        self.release_extent = self.radius
        self.foreshortened_release = False
        self.release_height_margin = 0
        if self.derived:
            release_width = np.linalg.norm(np.subtract(*cal.pitch[:2]))
            batting_width = np.linalg.norm(np.subtract(*cal.pitch[2:]))
            self.foreshortened_release = release_width < .5 * batting_width
        if self.foreshortened_release:
            # The automatic origin is on the ground. The visible ball can
            # first appear above it in the bowler's hand, especially with an
            # end-on camera. Keep enough vertical room for that release pose.
            self.release_extent = max(self.radius, min(.5 * release_width, .45 * self.length))
            self.release_height_margin = max(3 * self.release_extent, .35 * self.length)

    def at_release(self, point):
        if self.derived:
            # A high return passing down through the run-up is already in
            # flight. Use the same upper limit as the focused arm-motion tile
            # when this camera foreshortens the bowler's end.
            if self.foreshortened_release and point[1] < self.origin[1] - self.release_height_margin:
                return False
            delta = point - self.origin
            return (-self.runup <= delta @ self.axis <= self.release_extent
                    and abs(delta @ self.normal) <= self.half_width)
        return np.linalg.norm(point - self.origin) <= self.radius

    def in_flight(self, point):
        delta = point - self.origin
        along = delta @ self.axis
        return (-self.runup <= along <= self.end and
                abs(delta @ self.normal) <= self.half_width)

    @property
    def search_center(self):
        """Center a square detector crop over the complete release corridor."""
        if not self.derived:
            return self.origin
        return self.origin + self.axis * ((self.release_extent - self.runup) / 2)

    @property
    def search_radius(self):
        """Half-size of a square covering the calibrated release corridor."""
        if not self.derived:
            return self.radius
        along = (self.runup + self.release_extent) / 2
        return int(np.ceil(np.hypot(along, self.half_width)))

    def patch(self, frame):
        x, y = self.origin.astype(int)
        r = int(self.radius)
        upstream = self.origin - self.axis * self.runup if self.derived else self.origin
        u, v = upstream.astype(int)
        r = max(r, int(self.half_width)) if self.derived else r
        wide = self._motion_tile(frame, min(x, u)-r, min(y, v)-r, max(x, u)+r, max(y, v)+r)
        if not self.foreshortened_release:
            return wide
        # Also measure arm motion at a finer scale. Resizing the full run-up
        # can erase motion from a distant bowler.
        local_r = int(self.release_extent)
        local = self._motion_tile(frame, x-local_r, y-self.release_height_margin,
                                  x+local_r, y+local_r//2)
        return np.vstack((wide, local))

    def _motion_tile(self, frame, left, top, right, bottom):
        # Geometry can produce fractional pixel bounds (notably the vertical
        # margin for an end-on release area). NumPy image slices require ints.
        left, top, right, bottom = (int(round(value)) for value in (left, top, right, bottom))
        crop = frame[max(0, top):min(self.height, bottom+1),
                     max(0, left):min(self.width, right+1)]
        if not crop.size:
            return np.zeros((64, 64), dtype=np.uint8)
        return cv2.cvtColor(cv2.resize(crop, (64,64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

    @staticmethod
    def movement(previous, current):
        # Count distributed motion in the bowler area. A tiny flying ball alone
        # changes too few pixels to establish preparation or arm movement.
        if previous is None:
            return False
        changed = cv2.absdiff(previous, current) > 16
        return any(np.count_nonzero(tile) >= 45 for tile in np.split(changed, changed.shape[0] // 64))


@lru_cache(maxsize=24)
def _scan(path, stamp, size, start, end, fps, origin, p1, p2, reference, pitch):
    from .midline import MiddleLineCalibration
    cal = MiddleLineCalibration(list(p1), list(p2), list(reference), release_point=list(origin), pitch=pitch)
    cap = cv2.VideoCapture(path)
    try:
        area = ReleaseArea(cal, int(cap.get(3)), int(cap.get(4)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        stride = max(1, round(fps / 12))
        previous = None
        windows = []
        inspected = 0
        for i in range(start, end):
            if not cap.grab():
                raise ValueError(f"Video decoding ended early at frame {i}")
            if (i-start) % stride:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f"Cannot inspect frame {i}")
            patch = area.patch(frame)
            if previous is None or area.movement(previous, patch):
                lo, hi = max(start, i-round(fps*.5)), min(end, i+round(fps*1.6)+1)
                if windows and lo <= windows[-1][1]:
                    windows[-1] = (windows[-1][0], hi)
                else:
                    windows.append((lo, hi))
            previous = patch
            inspected += 1
        return tuple(windows), inspected
    finally:
        cap.release()


def scan_windows(path, cal, start, end, fps):
    if cal.release_point is None:
        raise ValueError("Mark the bowler's release position first")
    stat = Path(path).stat()
    return _scan(str(Path(path).resolve()), stat.st_mtime_ns, stat.st_size, start, end, fps,
                 tuple(cal.release_point), tuple(cal.p1), tuple(cal.p2), tuple(cal.bowler_reference),
                 tuple(map(tuple, cal.pitch)) if cal.pitch is not None else None)
