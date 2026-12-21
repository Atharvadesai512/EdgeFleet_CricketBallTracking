"""Verify pitch landmarks at contact without resampling the ball or its track."""

from dataclasses import replace

import cv2
import numpy as np


def warp_points(points, matrix):
    pts = np.asarray(points, dtype=np.float64)
    transform = np.asarray(matrix, dtype=float)
    if transform.shape == (2, 3):
        return pts @ transform[:, :2].T + transform[:, 2]
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), transform).reshape(pts.shape)


def reference_sample(frame, observation, views):
    """Undo camera displacement of the measured lower edge without inventing a box."""
    view = views.get(frame) or {}
    if view.get("alignment") == "aligned":
        return frame, observation
    if view.get("alignment") != "registered" or not view.get("pitch_motion"):
        return None
    inverse = np.linalg.inv(view["pitch_motion"]["matrix"])
    l, t, r, b = observation["box"]
    x = (l + r) / 2
    center, left, right, top = warp_points([[x, b], [l, b], [r, b], [x, t]], inverse)
    radius = np.linalg.norm(right - left) / 2
    u, v = center
    relative = dict(
        observation, box=[u - radius, v - np.linalg.norm(center - top), u + radius, v]
    )
    if observation.get("visible_edge"):
        relative["visible_edge"] = warp_points(
            observation["visible_edge"], inverse
        ).tolist()
    return frame, relative


def in_source_view(event, views):
    """Restore a pitch-relative fit to the exact source exposure for the decision."""
    view = views.get(event["frame"])
    event["camera_compensated"] = True
    if not view or view.get("alignment") not in ("aligned", "registered"):
        event.update(
            review_only=True,
            note="The camera view at the fitted contact could not be verified.",
        )
        return event
    if view.get("pitch_motion"):
        matrix = view["pitch_motion"]["matrix"]
        origin = np.asarray(event["point"])
        point = warp_points(origin, matrix)
        event["point"] = point.tolist()
        for name in ("timing_displacements", "edge_displacement"):
            if name in event:
                event[name] = (
                    warp_points(origin + event[name], matrix) - point
                ).tolist()
    return event


def marker_at_view(event, view):
    """Keep an earlier contact fixed on the ground in a moving replay."""
    if not view:
        return event
    if event.get("alignment") in ("moved", "unverified") or view["alignment"] in (
        "moved",
        "unverified",
    ):
        return None
    old = event.get("pitch_motion")
    new = view.get("pitch_motion")
    point = event["point"]
    if old:
        matrix = np.asarray(old["matrix"])
        inverse = (
            np.linalg.inv(matrix)
            if matrix.shape == (3, 3)
            else cv2.invertAffineTransform(matrix)
        )
        point = warp_points(point, inverse)
    if new:
        point = warp_points(point, new["matrix"])
    return dict(event, point=list(point))


def observations_at_contact(rows, event):
    """Compare release, speed and direction in the contact camera's coordinates.

    Use only transforms from the trace. A later calibration may have a
    different reference image, even though the source pixels are unchanged.
    """
    if not rows or "pitch_view" not in rows[0]:
        return rows
    target = next(
        (
            r["pitch_view"]
            for r in rows
            if r["frame"] == event["frame"] and "pitch_view" in r
        ),
        None,
    )
    if not target or target["alignment"] not in ("aligned", "registered"):
        return rows
    identities = {event.get("track_id"), event.get("approach_id")} - {None}
    result = []
    for row in rows:
        view = row.get("pitch_view")
        if not view or view["alignment"] not in ("aligned", "registered"):
            continue
        samples = []
        for item in row.get("observations", []):
            if item.get("path_id", item.get("id")) not in identities or item.get(
                "background_locked"
            ):
                continue
            left, top, right, bottom = item["box"]
            center = np.array([(left + right) / 2, (top + bottom) / 2])
            aligned = marker_at_view({**view, "point": center}, target)["point"]
            shift = np.asarray(aligned) - center
            samples.append(
                dict(item, box=(np.asarray(item["box"]) + np.tile(shift, 2)).tolist())
            )
        if samples:
            result.append(
                {
                    "frame": row["frame"],
                    "observations": samples,
                    "primary_id": row.get("primary_id"),
                }
            )
    return result


class PitchAlignment:
    """Anchor the marked line to background features in the original calibration."""

    def __init__(self, reference, calibration):
        self.anchors = []
        self.shape = reference.shape[:2]
        h, w = self.shape
        self.tolerance = min(6.0, max(2.0, calibration.get("band_px", 6.0)))
        radius = max(10, min(26, round(min(w, h) * 0.022)))
        locations = list(calibration["pitch"]) + [calibration["p1"], calibration["p2"]]
        self.landmarks = []
        self.locations = np.array(locations, dtype=float)
        self.projected = calibration.get("projected_rule")
        self.manual = bool(
            calibration.get("venue_line_confirmed") and not self.projected
        )
        self.release = calibration.get("release_point")
        if self.manual:
            self.scale = min(1.0, 480 / max(w, h))
            self.reference = self._view(reference)
            self.features = cv2.goodFeaturesToTrack(
                self.reference,
                180,
                0.004,
                max(4, min(self.reference.shape) * 0.024),
                blockSize=5,
            )
        for index, (u, v) in enumerate(locations):
            # Larger patches here than in the inexpensive live view check.
            # Clip at the frame boundary but preserve the original anchor.
            x, y = round(u), round(v)
            r = radius if min(x, y, w - x, h - y) <= 2 * radius else 2 * radius
            left, top = max(0, x - r), max(0, y - r)
            crop = reference[top : y + r, left : x + r]
            if min(crop.shape[:2]) < r:
                continue
            tile = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            if tile.std() >= 6:
                self.landmarks.append((index, left, top, tile))
        # Look beyond the mat too. The pitch itself is often nearly uniform.
        locations.extend(
            (u * w, v * h)
            for u in (0.1, 0.3, 0.5, 0.7, 0.9)
            for v in (0.22, 0.42, 0.62, 0.82)
        )
        for u, v in locations:
            x, y = round(u) - radius, round(v) - radius
            if x < 0 or y < 0 or x + 2 * radius > w or y + 2 * radius > h:
                continue
            template = cv2.cvtColor(
                reference[y : y + 2 * radius, x : x + 2 * radius], cv2.COLOR_BGR2GRAY
            )
            if template.std() >= 8:
                self.anchors.append((x, y, template))

    def check(self, frame):
        if frame.shape[:2] != self.shape:
            return "moved"
        matched = []
        for x, y, template in self.anchors:
            side = template.shape[0]
            margin = max(12, side // 2)
            left, top = max(0, x - margin), max(0, y - margin)
            area = cv2.cvtColor(
                frame[top : y + side + margin, left : x + side + margin],
                cv2.COLOR_BGR2GRAY,
            )
            _, peak, _, (u, v) = cv2.minMaxLoc(
                cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
            )
            if peak >= 0.8:
                matched.append((x, y, u + left - x, v + top - y))
        if len(matched) < 3:
            return "unverified"
        samples = np.asarray(matched)
        stable = samples[np.linalg.norm(samples[:, 2:], axis=1) <= self.tolerance]
        if (
            len(stable) >= 3
            and len(stable) > 0.5 * len(matched)
            and np.ptp(stable[:, 0]) > 0.22 * self.shape[1]
        ):
            return "aligned"
        return "moved" if len(stable) < len(matched) * 0.5 else "unverified"

    def _view(self, frame):
        if self.scale < 1:
            frame = cv2.resize(
                frame,
                None,
                fx=self.scale,
                fy=self.scale,
                interpolation=cv2.INTER_LINEAR,
            )
        # Suppress high-frequency aliasing before matching a subpixel pan.
        return cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0.75)

    def _follow_line(self, frame):
        """Register each view to the original image. Never integrate drift across frames."""
        view = self._view(frame)
        failed = {"alignment": "unverified", "pitch_motion": None}
        if np.array_equal(self.reference, view):
            return {"alignment": "aligned", "pitch_motion": None}
        if self.features is None or len(self.features) < 20:
            return failed
        options = {
            "winSize": (19, 19),
            "maxLevel": 3,
            "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 16, 0.03),
        }
        points, ok, error = cv2.calcOpticalFlowPyrLK(
            self.reference, view, self.features, None, **options
        )
        back, valid, _ = cv2.calcOpticalFlowPyrLK(
            view, self.reference, points, None, **options
        )
        good = (
            (ok.ravel() != 0)
            & (valid.ravel() != 0)
            & (error.ravel() < 20)
            & (np.linalg.norm(back - self.features, axis=2).ravel() < 1.1)
        )
        src, dst = self.features[good, 0], points[good, 0]
        if len(src) < max(16, len(self.features) * 0.17):
            return failed
        # Reserve independent near-line landmarks for checking the fit.
        mid = np.mean(self.locations[-2:], axis=0) * self.scale
        span = max(
            np.linalg.norm(self.locations[4] - self.locations[5]) * self.scale,
            min(view.shape) * 0.36,
        )
        near = np.flatnonzero(np.linalg.norm(src - mid, axis=1) < span * 0.93)
        hold = near[::3]
        fit = np.ones(len(src), dtype=bool)
        fit[hold] = False
        if len(hold) < 3 or fit.sum() < 10:
            return failed
        matrix, _ = cv2.findHomography(
            src[fit],
            dst[fit],
            method=cv2.RANSAC,
            ransacReprojThreshold=1.8,
            maxIters=200,
        )
        if matrix is None or not np.isfinite(matrix).all():
            return failed
        residual = np.linalg.norm(warp_points(src, matrix) - dst, axis=1)
        supported = residual < 2.0
        local = hold[supported[hold]]
        h, w = view.shape
        if (
            supported.sum() < max(14, 0.65 * len(src))
            or len(local) < max(3, 0.6 * len(hold))
            or np.ptp(src[supported, 0]) < 0.34 * w
            or np.ptp(src[supported, 1]) < 0.22 * h
            or np.linalg.norm(np.ptp(src[local], axis=0)) < 0.23 * span
        ):
            return failed
        s = self.scale
        down = np.array([[s, 0, (s - 1) / 2], [0, s, (s - 1) / 2], [0, 0, 1]])
        matrix = np.linalg.inv(down) @ matrix @ down
        moved = warp_points(self.locations, matrix)
        delta = np.linalg.norm(moved - self.locations, axis=1).max()
        before = np.diff(self.locations[:4], axis=0)
        after = np.diff(moved[:4], axis=0)
        ratios = np.linalg.norm(after, axis=1) / np.maximum(
            1, np.linalg.norm(before, axis=1)
        )
        if (
            not np.isfinite(moved).all()
            or not cv2.isContourConvex(np.float32(moved[:4]))
            or ratios.min() < 0.8
            or ratios.max() > 1.2
            or delta > 0.2 * max(self.shape)
            or np.linalg.det(matrix) <= 0
        ):
            return {"alignment": "moved", "pitch_motion": None}
        if delta < 0.75 and np.percentile(residual[local], 90) / self.scale < 1.5:
            return {"alignment": "aligned", "pitch_motion": None}
        return {
            "alignment": "registered",
            "pitch_motion": {
                "matrix": matrix.tolist(),
                "inliers": int(supported.sum()),
                "checks": len(local),
                "error_px": float(
                    np.ceil((np.percentile(residual[local], 90) + 0.65) / self.scale)
                ),
            },
        }

    def follow(self, view, search, tracker):
        if self.release is not None:
            point = None
            if view["alignment"] == "aligned":
                point = np.asarray(self.release, dtype=float)
            elif view["alignment"] == "registered":
                point = warp_points(self.release, view["pitch_motion"]["matrix"])
            tracker.release_point = point
            if search.enabled:
                search.release_point = point

    def draw(self, image, view):
        if not view or view["alignment"] not in ("aligned", "registered"):
            return
        points = self.locations
        if view.get("pitch_motion"):
            points = warp_points(points, view["pitch_motion"]["matrix"])
        pts = np.rint(points).astype(np.int32)
        cv2.polylines(image, [pts[:4]], True, (75, 220, 245), 1, cv2.LINE_AA)
        cv2.line(image, tuple(pts[4]), tuple(pts[5]), (255, 255, 255), 2, cv2.LINE_AA)

    def measure(self, frame):
        """Recover only small pans and uniform zooms supported by pitch features.

        Three independently matched corners constrain scale, rotation and
        translation. Both halfway patches must agree without entering the fit.
        A missing fourth corner limits the result to an advisory estimate.
        """
        if self.manual and frame.shape[:2] == self.shape:
            return self._follow_line(frame)
        status = self.check(frame)
        result = {"alignment": status, "pitch_motion": None}
        if status == "aligned" or not self.projected or frame.shape[:2] != self.shape:
            return result
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        margin = round(min(self.shape) * 0.08)
        src, dst = [], []
        for index, x, y, tile in self.landmarks:
            if index >= 4:
                break
            position = self.locations[index]
            left, top = max(0, x - margin), max(0, y - margin)
            h, w = tile.shape
            area = gray[top : y + h + margin, left : x + w + margin]
            best, match = 0.8, None
            for scale in (1.0, 0.92, 1.08):
                template = (
                    tile if scale == 1 else cv2.resize(tile, None, fx=scale, fy=scale)
                )
                if any(a < b for a, b in zip(area.shape, template.shape)):
                    continue
                _, score, _, (u, v) = cv2.minMaxLoc(
                    cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
                )
                if score >= best:
                    ratio = np.divide(template.shape[::-1], tile.shape[::-1])
                    match = [u + left, v + top] + (position - [x, y]) * ratio
                    best = score
            if match is not None:
                src.append(position)
                dst.append(match)
        if len(src) < 3:
            return result
        matrix, _ = cv2.estimateAffinePartial2D(
            np.float32(src), np.float32(dst), method=cv2.LMEDS
        )
        if matrix is None or not np.isfinite(matrix).all():
            return result
        linear, offset = matrix[:, :2], matrix[:, 2]
        if not 0.88 <= np.linalg.norm(linear[0]) <= 1.12 or abs(linear[0, 1]) > 0.05:
            return result
        residual = np.linalg.norm(
            np.asarray(src) @ linear.T + offset - dst, axis=1
        ).max()
        moved = self.locations @ linear.T + offset
        if (
            residual > self.tolerance
            or np.linalg.norm(moved - self.locations, axis=1).max() > margin
        ):
            return result
        # Check each side independently at the projected halfway line. A
        # straight edge can slide along itself, so check the predicted patch
        # directly instead of searching for a second high correlation.
        support = 0
        for index, x, y, tile in self.landmarks:
            if index < 4:
                continue
            h, w = tile.shape
            local = np.column_stack((linear, linear @ [x, y] + offset))
            patch = cv2.warpAffine(
                gray, local, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
            )
            if cv2.matchTemplate(patch, tile, cv2.TM_CCOEFF_NORMED)[0, 0] >= 0.8:
                support += 1
        if support != 2:
            return result
        verified = len(src) == 4 and residual <= 2
        return {
            "alignment": "registered" if verified else "estimated",
            "pitch_motion": {
                "matrix": matrix.tolist(),
                "corners": len(src),
                "error_px": float(np.ceil(residual + 2)),
            },
        }


def contact_geometry(cal, event):
    """Transform only the run calibration, once, in the contact frame."""
    motion = event.get("pitch_motion")
    if (
        not (cal.projected_rule or cal.venue_line_confirmed)
        or not motion
        or event.get("alignment") not in ("registered", "estimated")
    ):
        return cal
    matrix = np.asarray(motion["matrix"], dtype=float)

    def transform(p):
        if p is None:
            return None
        return warp_points(p, matrix).tolist()

    return replace(
        cal,
        pitch=transform(cal.pitch),
        p1=transform(cal.p1),
        p2=transform(cal.p2),
        release_point=transform(cal.release_point),
        batsman_point=transform(cal.batsman_point),
        bowler_reference=transform(cal.bowler_reference),
    )


def check_preview(contact, guard, frame):
    if contact and guard and guard.check(frame) != "aligned":
        return {
            **contact,
            "outcome": "REVIEW",
            "outcome_label": "REVIEW NEEDED",
            "reason": "Camera alignment changed or could not be confirmed. Check the pitch.",
            "prediction": None,
            "line_comparison": None,
        }
    return contact
