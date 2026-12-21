"""First-bounce estimation and the underarm turf no-ball decision.

The ball detector is not a bounce detector.  This module works on the *ball
track* produced by :mod:`umpire.delivery` and looks for the first ground
contact from the shape of the trajectory over time.

Why an impulse detector
-----------------------
A ball in flight moves through the image smoothly: its velocity changes a
little from frame to frame (perspective and gravity), but the change is slow
and steady.  Hitting the ground is an *impulse*: the velocity changes sharply
between two consecutive frames and then stays at the new value.  So the
detector compares, at every interior sample, the velocity after the candidate
frame with the velocity before it, and normalises that jump by the typical
jump of the whole track.  A smooth arc scores near zero; a real impact scores
high.  This is why a parabola's apex - a gradual direction change - is not
mistaken for a bounce, and why a bounce does not have to be the lowest point
of the track, a direction reversal, or a gap in the detections.

Supporting evidence (used together, never alone):

* direction reversal (the ball rebounds instead of continuing through),
* a change of speed (the impact costs energy),
* persistence (the new velocity is kept for the next frames, so it is not a
  one-frame detection outlier),
* detector confidence around the candidate.

The contact moment is the intersection of the two fitted velocity lines, and
the contact point is the ball's bottom-centre at that moment.  Every result
carries an uncertainty in pixels; if the evidence is not there, no bounce is
reported and the delivery is REVIEW.

Only the first impact is judged.  Later bounces are ignored by construction
because the earliest candidate that carries real evidence is chosen.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import cv2
import numpy as np

from .delivery import BallSample, DeliveryEvent
from .midline import MiddleLineCalibration
from .settings import UmpireSettings

EPS = 1e-6

OUTCOME_LABELS = {
    "LEGAL": "FAIR DELIVERY",
    "NO_BALL": "NO-BALL",
    "REVIEW": "UNDETERMINED",
}


# --------------------------------------------------------------------- events
@dataclass
class BounceCandidate:
    """One possible ground-contact frame, with the evidence behind it."""

    index: int
    frame: float
    point: np.ndarray
    score: float
    impulse: float
    reversal: float
    speed_change: float
    conf: float
    persistence: float

    def to_dict(self) -> dict:
        return {
            "frame": int(round(self.frame)),
            "point": [round(float(self.point[0]), 1), round(float(self.point[1]), 1)],
            "score": round(float(self.score), 3),
            "impulse": round(float(self.impulse), 3),
            "reversal": round(float(self.reversal), 3),
            "speed_change": round(float(self.speed_change), 3),
            "persistence": round(float(self.persistence), 3),
            "conf": round(float(self.conf), 3),
        }


@dataclass
class BounceEvent:
    """A confirmed first ground contact."""

    frame: int
    time_s: float
    point: np.ndarray
    radius_px: float
    uncertainty_px: float
    score: float
    candidates: list[BounceCandidate] = field(default_factory=list)
    samples_before: int = 0
    samples_after: int = 0
    speed_in_px_s: float = 0.0
    method: str = "velocity-impulse"
    evidence_type: str = "fitted_contact"
    spatial_floor_px: Optional[float] = None
    timing_displacements: Optional[np.ndarray] = field(default=None, repr=False)
    extra_uncertainty_px: float = 0.0

    def uncertainty_along(self, normal: np.ndarray) -> float:
        if self.timing_displacements is None or self.spatial_floor_px is None:
            return self.uncertainty_px
        timing = float(np.max(np.abs(self.timing_displacements @ normal)))
        return max(self.spatial_floor_px, timing) + self.extra_uncertainty_px

    def to_dict(self) -> dict:
        return {
            "frame": int(self.frame),
            "time_s": round(float(self.time_s), 3),
            "point": [round(float(self.point[0]), 1), round(float(self.point[1]), 1)],
            "radius_px": round(float(self.radius_px), 1),
            "uncertainty_px": round(float(self.uncertainty_px), 1),
            "score": round(float(self.score), 3),
            "method": self.method,
            "evidence_type": self.evidence_type,
            "samples_before": int(self.samples_before),
            "samples_after": int(self.samples_after),
            "speed_in_px_s": round(float(self.speed_in_px_s), 1),
            "candidates": [c.to_dict() for c in self.candidates],
        }


# ------------------------------------------------------------------- helpers
def ground_point(sample: BallSample) -> np.ndarray:
    """Bottom-centre of the detected ball: the point that touches the ground."""
    return np.array([sample.x, sample.y + sample.height / 2.0], dtype=float)


def _slope(t: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Velocity ``(vx, vy)`` in pixels per frame from a least-squares line."""
    if len(t) < 2:
        return np.zeros(2, dtype=float)
    vx = float(np.polyfit(t, x, 1)[0])
    vy = float(np.polyfit(t, y, 1)[0])
    return np.array([vx, vy], dtype=float)


def _normalise(values: np.ndarray) -> np.ndarray:
    if len(values) == 0:
        return values
    lo = float(np.min(values))
    hi = float(np.max(values))
    if hi - lo < EPS:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


# ----------------------------------------------------------------- detection
def detect_first_bounce(
    samples: Sequence[BallSample],
    settings: UmpireSettings,
    fps: float = 60.0,
    candidate_evidence: Optional[dict] = None,
) -> tuple[Optional[BounceEvent], str]:
    """Find the first ground contact in a ball track.

    Returns ``(event, reason)``.  ``event`` is ``None`` when the track does not
    support a bounce call, and ``reason`` explains why in operator language.
    """
    usable = [s for s in samples if s.conf is None or s.conf >= settings.bounce_min_conf]
    if sum(s.conf is not None for s in usable) < 2:
        return None, "Too few independent ball detections to establish a trajectory"
    if len(usable) < settings.bounce_min_samples:
        return None, (
            f"ball track too short ({len(usable)} usable detection(s), "
            f"need {settings.bounce_min_samples})"
        )

    seen: dict[int, BallSample] = {}
    for s in usable:
        prev = seen.get(s.frame)
        if prev is None or (s.conf or 0) > (prev.conf or 0):
            seen[s.frame] = s
    pts = [seen[k] for k in sorted(seen)]
    if len(pts) < settings.bounce_min_samples:
        return None, f"ball track has only {len(pts)} distinct frames"

    t = np.array([s.frame for s in pts], dtype=float)
    g = np.array([[s.x, s.y] for s in pts], dtype=float)
    gx, gy = g[:, 0], g[:, 1]
    radius = np.array([max(1.0, s.height / 2.0) for s in pts], dtype=float)
    conf = np.array([s.conf or 0 for s in pts], dtype=float)

    lo = max(3, int(settings.bounce_min_pre_samples))
    last_k = min(len(pts) - int(settings.bounce_post_samples), len(pts) - 2)
    if last_k < lo:
        return None, (
            "ball track ended before the bounce could be confirmed "
            f"({len(pts)} detections; a confirmed bounce needs "
            f"{lo} before and {settings.bounce_post_samples} after it)"
        )

    # Per-sample velocity (3-point fits) and the change between frames: a
    # ground impact is a single-frame spike, a smooth arc is nearly constant.
    vel = np.zeros((len(pts), 2))
    for i in range(len(pts)):
        a, b = max(0, i - 1), min(len(pts), i + 2)
        vel[i] = _slope(t[a:b], gx[a:b], gy[a:b])
    accel = np.zeros(len(pts))
    for i in range(1, len(pts)):
        accel[i] = float(np.linalg.norm(vel[i] - vel[i - 1]))
    interior = accel[lo:last_k + 1]
    baseline = float(np.median(interior)) if len(interior) else 0.0
    baseline = max(baseline, 0.35)  # px/frame^2: anything below this is jitter

    candidates: list[BounceCandidate] = []
    for k in range(lo, last_k + 1):
        local_conf = float(np.mean(conf[max(0, k - 2):k + 2]))
        pre = slice(max(0, k - 2), k)
        post = slice(k, min(len(pts), k + 3))
        if (pre.stop - pre.start) < 2 or (post.stop - post.start) < 2:
            continue
        vb = vel[pre].mean(axis=0)
        va = vel[post].mean(axis=0)
        speed_in = float(np.linalg.norm(vb))
        speed_out = float(np.linalg.norm(va))

        # Impulse: how far above the track's own smooth acceleration this
        # single-frame velocity change is.
        ratio = accel[k] / baseline
        impulse = float(min(1.0, max(0.0, (ratio - 1.0) / 2.5)))
        if impulse <= 0.05:
            continue  # an ordinary smooth change of direction

        # Direction reversal (a rebound, not a pass-through).
        if speed_in > baseline and speed_out > EPS:
            cos = float(np.dot(vb, va) / (speed_in * speed_out))
            reversal = float(min(1.0, max(0.0, -cos)))
        else:
            reversal = 0.0

        speed_change = float(min(1.0, abs(speed_out - speed_in) / max(speed_in, baseline)))

        # Persistence: the new velocity survives the next frames.
        later = slice(k + 2, min(len(pts), k + 6))
        if (later.stop - later.start) >= 2:
            vl = _slope(t[later], gx[later], gy[later])
            diff = float(np.linalg.norm(vl - va))
            persistence = float(min(1.0, max(0.0, 1.0 - diff / max(speed_out, baseline))))
        else:
            persistence = 0.4

        conf_term = float(min(1.0, local_conf / 0.45))
        score = (
            0.42 * impulse
            + 0.20 * reversal
            + 0.14 * speed_change
            + 0.10 * persistence
            + 0.14 * conf_term
        )
        if impulse < 0.30 or k + 2 >= len(t):
            continue
        # A speed change on the descending approach cannot be a ground rebound.
        # Apply the physical direction test before ordering possible contacts.
        approach = _slope(t[k-3:k], gx[k-3:k], gy[k-3:k])
        departure = _slope(t[k:k+3], gx[k:k+3], gy[k:k+3])
        change = departure - approach
        if approach[1] <= 0 or -change[1] < max(2*baseline, abs(change[0]), radius[k]*0.35):
            continue
        if departure[1] > 0.55 * approach[1]:
            continue
        # Forward travel survives a bounce. Measure rebound along image vertical
        # as well as the full velocity vector in an upright camera view.
        vertical_reversal = float(np.clip(-departure[1] / max(approach[1], EPS), 0, 1))
        score += 0.20 * max(0, vertical_reversal - reversal)
        reversal = max(reversal, vertical_reversal)
        candidates.append(
            BounceCandidate(
                index=k,
                frame=float(t[k]),
                point=np.array([gx[k], gy[k] + radius[k]], dtype=float),
                score=float(score),
                impulse=float(impulse),
                reversal=float(reversal),
                speed_change=float(speed_change),
                conf=local_conf,
                persistence=float(persistence),
            )
        )

    if not candidates:
        return None, (
            "no bounce event confirmed: the trajectory shows no impact "
            "(no velocity impulse above the track's own jitter)"
        )

    # Adjacent impulse samples can describe the same impact. Never choose a
    # later cluster when the first cluster was ambiguous.
    first_cluster = [c for c in candidates if c.frame <= candidates[0].frame + 2]
    chosen = max(first_cluster, key=lambda c: c.score)
    if candidate_evidence is not None:
        candidate_evidence["candidate"] = chosen.to_dict()
    k = chosen.index
    incoming = _slope(t[k-3:k], gx[k-3:k], gy[k-3:k])
    departing = _slope(t[k:k+3], gx[k:k+3], gy[k:k+3])
    lateral_deflection = incoming[0]*departing[0] < 0 and abs(incoming[0]-departing[0]) > radius[k]
    # Appearance tracking has no detector confidence. A sustained visible
    # descent and rebound can independently corroborate the impact.
    observed_turn = (np.all(np.diff(t[k-3:k+3]) == 1)
                     and np.all(np.diff(gy[k-3:k]) > 0)
                     and np.all(np.diff(gy[k:k+3]) < 0)
                     and gy[k-1]-gy[k-3] > radius[k]
                     and gy[k]-gy[k+2] > radius[k]
                     and chosen.persistence > 0.65)
    if chosen.score < settings.bounce_min_score and not observed_turn:
        return None, "An earlier possible contact could not be resolved"
    for left in np.flatnonzero(np.diff(t[:k+3]) > 1):
        gap = t[left+1] - t[left]
        if gap == 2 and left < k-2:
            continue
        # A short omission on an otherwise continuous approach can be checked
        # against measured velocity on BOTH sides. Never bridge the impact.
        if 1 <= left < k-2 and gap <= 3 and gap/fps <= 0.06:
            before = (g[left]-g[left-1])/(t[left]-t[left-1])
            after = (g[left+2]-g[left+1])/(t[left+2]-t[left+1])
            bridge = (g[left+1]-g[left])/gap
            tolerance = max(radius[left], 0.25*np.linalg.norm(bridge))
            if before[1] > 0 and after[1] > 0 and max(np.linalg.norm(before-bridge),
                                                       np.linalg.norm(after-bridge)) <= tolerance:
                continue
        return None, "A gap in the approach or rebound could hide the first contact"
    if lateral_deflection:
        return None, "Possible bat or lateral deflection at the impact"
    event = _refine(chosen, candidates, t, gx, gy, radius, conf, fps)
    if event is None:
        return None, "bounce candidate found but the contact point could not be fixed"
    if observed_turn:
        event.evidence_type = "fitted_contact_with_consecutive_turn"
    return event, ""


def _refine(
    cand: BounceCandidate,
    all_candidates: Sequence[BounceCandidate],
    t: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    radius: np.ndarray,
    conf: np.ndarray,
    fps: float,
) -> Optional[BounceEvent]:
    """Fix the contact frame/point as the meeting point of the two arcs."""
    k = cand.index
    pre = slice(max(0, k - 4), k)
    post = slice(k, min(len(t), k + 4))
    if (pre.stop - pre.start) < 2 or (post.stop - post.start) < 2:
        return None

    fy_pre = np.polyfit(t[pre], gy[pre], 1)
    fy_post = np.polyfit(t[post], gy[post], 1)
    fx_pre = np.polyfit(t[pre], gx[pre], 1)
    fx_post = np.polyfit(t[post], gx[post], 1)

    denom = fy_pre[0] - fy_post[0]
    t_star = (fy_post[1] - fy_pre[1]) / denom if abs(denom) > 1e-9 else float(t[k])
    t_lo = float(t[k - 1])
    t_hi = float(t[k + 1])
    if not (t_lo - 0.5 <= t_star <= t_hi + 0.5):
        return None

    y_star = float(np.mean([np.polyval(fy_pre, t_star), np.polyval(fy_post, t_star)]))
    x_star = float(np.mean([np.polyval(fx_pre, t_star), np.polyval(fx_post, t_star)]))

    resid_pre = float(np.sqrt(np.mean((gy[pre] - np.polyval(fy_pre, t[pre])) ** 2)))
    resid_post = float(np.sqrt(np.mean((gy[post] - np.polyval(fy_post, t[post])) ** 2)))
    local_radius = float(np.interp(t_star, t, radius))
    local_conf = float(np.mean(conf[pre]) * 0.5 + np.mean(conf[post]) * 0.5)

    vy_pre = abs(float(fy_pre[0]))
    vy_post = abs(float(fy_post[0]))
    uncertainty = max(
        2.0,
        0.35 * local_radius + 0.6 * (resid_pre + resid_post) + 0.10 * max(vy_pre, vy_post),
    )
    x_residual = max(np.std(gx[w] - np.polyval(fit, t[w])) for w, fit in ((pre, fx_pre), (post, fx_post)))
    fit_disagreement = abs(np.polyval(fx_pre, t_star) - np.polyval(fx_post, t_star))
    contact_timing_error = max(0.25, 2 * (resid_pre + resid_post) / max(abs(denom), EPS))
    spatial_floor = max(uncertainty, local_radius * 0.5, 2 * x_residual, fit_disagreement)
    timing_displacements = contact_timing_error * np.array(
        [[fx_pre[0], fy_pre[0]], [fx_post[0], fy_post[0]]])
    extra_uncertainty = 0.0
    if local_conf < 0.25:
        extra_uncertainty += local_radius
    if t_star < t[0] + 1 or t_star > t[-1] - 1:
        extra_uncertainty += 0.5 * local_radius
    uncertainty = max(spatial_floor, np.max(np.linalg.norm(timing_displacements, axis=1))) + extra_uncertainty

    speed_in = float(np.hypot(fx_pre[0], fy_pre[0]) * max(fps, 1e-6))
    return BounceEvent(
        frame=int(round(t_star)),
        time_s=float(t_star / max(fps, 1e-6)),
        point=np.array([x_star, y_star + local_radius], dtype=float),
        radius_px=local_radius,
        uncertainty_px=float(uncertainty),
        score=float(cand.score),
        candidates=sorted(all_candidates, key=lambda c: c.frame)[:6],
        samples_before=int(k),
        samples_after=int(len(t) - k),
        speed_in_px_s=speed_in,
        spatial_floor_px=float(spatial_floor),
        timing_displacements=timing_displacements,
        extra_uncertainty_px=float(extra_uncertainty),
    )


# -------------------------------------------------------------------- judging
@dataclass
class BounceDecision:
    outcome: str
    side: str
    reason: str
    evidence_level: str
    signed_px: Optional[float] = None
    distance_px: Optional[float] = None
    uncertainty_px: Optional[float] = None
    bounce: Optional[BounceEvent] = None
    details: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return OUTCOME_LABELS.get(self.outcome, self.outcome)

    def to_dict(self) -> dict:
        return {
            "outcome": self.outcome,
            "outcome_label": self.label,
            "side": self.side,
            "reason": self.reason,
            "evidence_level": self.evidence_level,
            "signed_px": None if self.signed_px is None else round(float(self.signed_px), 1),
            "distance_px": None if self.distance_px is None else round(float(self.distance_px), 1),
            "uncertainty_px": None if self.uncertainty_px is None else round(float(self.uncertainty_px), 1),
            "bounce": self.bounce.to_dict() if self.bounce else None,
            **self.details,
        }


def detect_local_contact(samples, fps, candidate, *, provisional=False):
    """Fit the earliest supported turn from a short, measured contact window."""
    if not candidate:
        return None
    by_frame = {s.frame: s for s in samples}
    anchor = int(candidate["frame"])
    for center in range(anchor - 1, anchor + 2):
        window = [by_frame.get(i) for i in range(center - 3, center + 4)]
        if any(s is None for s in window):
            continue
        approach = [s for s in samples if center - 5 <= s.frame < center] if provisional else window[:4]
        rebound = [s for s in samples if center < s.frame <= center + 5] if provisional else window[4:]
        if sum(s.conf is not None for s in approach) < 2 or sum(
                s.conf is not None for s in rebound) < (2 if provisional else 1):
            continue
        points = np.array([s.point for s in window])
        radii = np.array([s.radius_px for s in window])
        radius = float(np.median(radii))
        step = np.diff(points, axis=0)
        # A ground rebound keeps moving down the pitch. A reversal across
        # the image can instead be a bat strike or a tracking switch.
        forward = np.sum(step[:3], axis=0)
        if min(np.linalg.norm(forward), np.linalg.norm(step[3:].sum(axis=0))) < 2 * radius:
            continue
        if not (np.all(step[:3, 1] > 0) and np.all(step[3:, 1] < 0)
                and min(step[:3, 1].sum(), -step[3:, 1].sum()) > 2 * radius
                and np.all(step[:, 0] * forward[0] > 0)
                and min(radii) >= .4 * max(radii)):
            continue
        # Earlier gaps may conceal a bounce. Permit only short gaps before
        # this local approach, with consistent forward travel and no rise.
        prior = [s for s in samples if s.frame <= center - 3]
        gaps = [(a, b) for a, b in zip(prior, prior[1:]) if b.frame - a.frame > 1]
        if any(b.frame-a.frame > (5 if provisional else 3) or (b.frame-a.frame)/fps > .13
               or (provisional and (center-b.frame < 6 or b.y <= a.y))
               or (b.x-a.x)*forward[0] <= 0 or b.y < a.y-radius for a, b in gaps):
            continue
        timestamps = np.array([s.frame for s in window], dtype=float)
        conf = np.array([s.conf or 0 for s in window])
        contact = BounceCandidate(
            index=3, frame=float(center), point=ground_point(window[3]),
            score=candidate["score"], impulse=candidate["impulse"],
            reversal=candidate["reversal"], speed_change=candidate["speed_change"],
            conf=float(conf.mean()), persistence=candidate["persistence"],
        )
        fitted = _refine(contact, [contact], timestamps, points[:, 0], points[:, 1], radii, conf, fps)
        if fitted is not None:
            fitted.method = "v3-local-change-point"
            fitted.evidence_type = "fitted_contact_with_consecutive_turn"
            return fitted
    return None


def judge_first_bounce(
    cal: MiddleLineCalibration,
    event: DeliveryEvent,
    settings: UmpireSettings,
    fps: float = 60.0,
    *,
    local_contact: bool = False,
) -> BounceDecision:
    """Decide LEGAL / NO-BALL / REVIEW from the first bounce only."""
    details: dict = {
        "line": {
            "p1": [round(float(v), 1) for v in cal.p1],
            "p2": [round(float(v), 1) for v in cal.p2],
            "convention": cal.line_convention,
            "band_px": cal.band_px,
        },
        "track_start": None,
    }
    if not event.samples:
        return BounceDecision("REVIEW", "unknown", "no ball track for this delivery",
                              "insufficient", details=details)

    first = event.samples[0]
    start_signed = cal.signed_bowler_px(ground_point(first))
    details["track_start"] = {
        "frame": int(first.frame),
        "point": [round(float(first.x), 1), round(float(first.y), 1)],
        "signed_bowler_px": round(float(start_signed), 1),
        "side": cal.side_of(ground_point(first)),
    }
    bounce, why = detect_first_bounce(event.samples, settings, fps=fps, candidate_evidence=details)
    if bounce is None and local_contact and why == "A gap in the approach or rebound could hide the first contact":
        bounce = detect_local_contact(event.samples, fps, details.get("candidate"))
    if bounce is None:
        return BounceDecision("REVIEW", "unknown", why, "insufficient", details=details)

    details["frames_after_start"] = int(bounce.frame - first.frame)
    return classify_contact(cal, bounce, details)


def classify_contact(cal: MiddleLineCalibration, bounce: BounceEvent, details=None) -> BounceDecision:
    """Classify an established ground contact in source-image coordinates."""
    details = {**(details or {}), "calibration_band_px": cal.band_px,
               "calibration_verified": cal.verified}
    details.pop("limiting_pitch_clearance_px", None)
    p = bounce.point
    position_uncertainty = float(bounce.uncertainty_px)
    if (not cal.verified or not np.isfinite(p).all()
            or not np.isfinite(position_uncertainty) or position_uncertainty < 0):
        details.update(pitch_status="unverified", decision_boundary="calibration")
        return BounceDecision("REVIEW", "unknown", "Verify the calibration and contact coordinates",
                              "insufficient", bounce=bounce, details=details)

    signed = cal.signed_bowler_px(p)
    distance = abs(signed)
    line_uncertainty = bounce.uncertainty_along(cal.normal)
    uncertainty = line_uncertainty + cal.band_px
    details.update(pitch_status="not_calibrated", pitch_boundary_signed_px=None,
                   pitch_uncertainty_px=round(position_uncertainty, 1),
                   pitch_polygon_at_contact=cal.pitch, decision_boundary="middle_line",
                   normalized_pitch_contact=cal.normalized_ground_contact(p))
    # The edges joining opposite halves are the physical sidelines in this
    # camera projection. The end lines and image border do not define width.
    if cal.pitch is not None:
        polygon = np.asarray(cal.pitch, dtype=float)
        neighbours = np.roll(polygon, -1, axis=0)
        sides = np.array([cal.signed_bowler_px(q) for q in polygon])
        lateral = sides * np.roll(sides, -1) < 0
        if cal.tournament_rule:
            position = details["normalized_pitch_contact"]
            if not position or not 0 <= position[1] <= 1 or np.count_nonzero(lateral) != 2:
                details["decision_boundary"] = "calibration"
                return BounceDecision("REVIEW", "unknown", "Verify contact between both pitch ends",
                                      "insufficient", signed, distance, uncertainty, bounce, details)
        if np.count_nonzero(lateral) == 2:
            a, b = polygon[lateral], neighbours[lateral]
            edges = b - a
            normals = np.column_stack((-edges[:, 1], edges[:, 0]))
            normals /= np.linalg.norm(normals, axis=1)[:, None]
            normals *= np.sign(np.sum((polygon.mean(axis=0)-a)*normals, axis=1))[:, None]
            clearances = np.sum((p-a)*normals, axis=1)
            bounds = np.array([bounce.uncertainty_along(normal) for normal in normals])
            closest = int(np.argmin(clearances))
            limiting = int(np.argmin(clearances-bounds))
            outside = bool(np.any(clearances < -bounds))
            inside = bool(np.all(clearances > bounds))
            details.update(pitch_status="outside" if outside else "inside" if inside else "boundary_overlap",
                           pitch_boundary_signed_px=round(float(clearances[closest]), 1),
                           limiting_pitch_clearance_px=round(float(clearances[limiting]), 1),
                           pitch_uncertainty_px=round(float(bounds[limiting]), 1))
            if outside:
                details["decision_boundary"] = "pitch"
                return BounceDecision(
                    "NO_BALL", "outside_pitch", "First bounce is outside a calibrated sideline",
                    "clear", signed, distance, uncertainty, bounce, details,
                )

    conflict = cal.image_midpoint_conflict(details["normalized_pitch_contact"])
    if conflict:
        details["decision_boundary"] = "calibration"
        return BounceDecision("REVIEW", "unknown", conflict, "insufficient",
                              signed, distance, uncertainty, bounce, details)

    if signed < -uncertainty and details["pitch_status"] != "inside":
        needs_edges = details["pitch_status"] == "not_calibrated"
        details["decision_boundary"] = "calibration" if needs_edges else "pitch"
        reason = ("Verify both physical sidelines in the calibrated frame" if needs_edges
                  else "First-contact uncertainty overlaps a calibrated sideline")
        return BounceDecision("REVIEW", "batsman", reason, "insufficient",
                              signed, distance, uncertainty, bounce, details)

    side = cal.side_of(p)
    if distance <= cal.band_px:
        # The projected line has no painted width. The uncertainty band
        # cannot turn a nearby batter-side contact into a no-ball.
        if cal.tournament_rule:
            if distance <= .5 and (bounce.evidence_type == "reviewed_contact" or line_uncertainty == 0):
                return BounceDecision("NO_BALL", "on_line", "Verified first contact on the no-ball line",
                                      "clear", signed, distance, uncertainty, bounce, details)
            return BounceDecision("REVIEW", "on_line", "Check first contact against the no-ball line",
                                  "marginal", signed, distance, uncertainty, bounce, details)
        if distance + line_uncertainty > cal.band_px:
            return BounceDecision("REVIEW", "on_line", "Location uncertainty overlaps the edge of the line",
                                  "marginal", signed, distance, uncertainty, bounce, details)
        boundary_outcomes = {"legal": "LEGAL", "no_ball": "NO_BALL"}
        outcome = boundary_outcomes.get(cal.line_convention)
        if outcome and (outcome == "NO_BALL" or details["pitch_status"] == "inside"):
            return BounceDecision(outcome, "on_line", "First contact is inside the configured line band",
                                  "clear", signed, distance, uncertainty, bounce, details)
        return BounceDecision(
            "REVIEW", "on_line",
            "First contact is inside the calibrated middle-line band",
            "marginal", signed, distance, uncertainty, bounce, details,
        )

    margin = distance - uncertainty
    if margin <= 0:
        return BounceDecision(
            "REVIEW", side,
            f"first bounce is {distance:.0f} px from the line, inside the "
            f"+/-{uncertainty:.0f} px measurement uncertainty",
            "insufficient", signed, distance, uncertainty, bounce, details,
        )

    level = "clear" if margin > 2.0 * cal.band_px + 4.0 else "marginal"
    if side == "batsman":
        return BounceDecision(
            "LEGAL", side,
            f"first bounce {distance:.0f} px on the batsman's side of the line "
            f"(±{uncertainty:.0f} px)",
            level, signed, distance, uncertainty, bounce, details,
        )
    return BounceDecision(
        "NO_BALL", side,
        f"first bounce {distance:.0f} px on the bowler's side of the line "
        f"(±{uncertainty:.0f} px)",
        level, signed, distance, uncertainty, bounce, details,
    )

def classify_full_toss(cal: MiddleLineCalibration, event: DeliveryEvent, decision: BounceDecision,
                       offsets=None, *, reversal_frame=None) -> BounceDecision:
    """Accept a measured airborne crossing from a continuous verified release."""
    candidate = decision.details.get("candidate")
    if (not cal.verified or decision.bounce is not None or (candidate and reversal_frame is None)
            or len(event.samples) < 6):
        return decision
    points, margins = [], []
    gap_used = False
    for index, sample in enumerate(event.samples):
        if candidate and sample.frame > candidate["frame"]:
            break
        if index and sample.frame != event.samples[index-1].frame + 1:
            # One bracketed omission well before the strike can preserve
            # continuous flight if measured motion on both sides agrees.
            if (reversal_frame is None or gap_used or index < 2 or index+1 >= len(event.samples)
                    or candidate["frame"] - sample.frame < 6):
                return decision
            a, b, c, d = event.samples[index-2:index+2]
            if (c.frame-b.frame != 2 or b.frame-a.frame != 1 or d.frame-c.frame != 1
                    or max(np.linalg.norm((c.point-b.point)/2-v)
                           for v in (b.point-a.point,d.point-c.point)) > b.radius_px):
                return decision
            gap_used = True
        if offsets is not None and offsets.get(sample.frame) is None:
            return decision
        point = sample.point if offsets is None else sample.point - offsets[sample.frame]
        points.append(point)
        radius = max(1.0, sample.height / 2)
        margins.append(cal.signed_bowler_px(point))
        clearance = cal.band_px + radius + (3 if offsets is not None else 0)
        if index == 0 and margins[0] <= clearance:
            return decision
        if index < 5 or margins[-1] >= -clearance:
            continue
        if (reversal_frame is None
                and margins[-2] >= -(cal.band_px + event.samples[index-1].height / 2
                                     + (3 if offsets is not None else 0))):
            continue
        # A first impact or deflection cannot be inferred away from a gap or
        # a sharp turn. Check the observed flight through the crossing.
        xy = np.asarray(points)
        # Perspective can make the projected ball accelerate horizontally
        # as it approaches the camera. Check height against measured progress.
        noise = max(2.0, float(np.median([s.height for s in event.samples[:index+1]])) / 2)
        if reversal_frame is None:
            progress = np.asarray(margins)
            ordinate = xy[:, 1]
        else:
            tail = xy[-12:]
            chord = tail[-1]-tail[0]
            chord /= np.linalg.norm(chord)
            progress = (tail-tail[0]) @ chord
            ordinate = (tail-tail[0]) @ np.array([-chord[1], chord[0]])
        u = (progress - progress.mean()) / np.ptp(progress)
        fit = np.polynomial.polynomial.polyfit(u, ordinate, 2)
        residual = ordinate - np.polynomial.polynomial.polyval(u, fit)
        vertical_steps = np.diff(xy[:, 1])
        if (np.any(np.diff(margins) > noise)
                or np.any(np.abs(residual) > noise)
                or np.any((vertical_steps[:-1] > noise / 2) & (vertical_steps[1:] < -noise / 2))
                or (reversal_frame is None and fit[2] < -noise)):
            return decision
        details = {**decision.details, "calibration_verified": True,
                   "decision_boundary": "middle_line", "crossing_verified_frame": sample.frame}
        if reversal_frame is not None:
            details["rejected_bounce_candidate"] = details.pop("candidate")
            details["bat_reversal_verified_frame"] = reversal_frame
            reason = "Airborne crossing followed by measured ball reversal at the batter"
        else:
            reason = "Continuous airborne flight crossed the middle line before any observed bounce"
        return BounceDecision("LEGAL", "batsman", reason, "clear", details=details)
    return decision
