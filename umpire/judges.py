"""Umpiring checks: front-foot no-ball and wide ball.

Design notes
------------
* Both checks work in image space against calibrated lines, so they do not
  depend on projecting a ball at unknown height onto the ground plane.
* Every check returns an *uncertainty* in the same unit as its measurement.
  A call is only made when the measurement clears that uncertainty; otherwise
  the verdict is ``UNCERTAIN`` and the delivery goes to the umpire.
* The checks are independent: adding another law later means adding one more
  judge and listing it in :data:`CHECKS`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .calibration import PitchCalibration
from .delivery import BallSample, DeliveryEvent, FootObserver, FootRecord
from .settings import UmpireSettings

CHECKS = ("front_foot", "wide")

VERDICT_LABELS = {
    "LEGAL": "Legal ball",
    "NO_BALL": "Front-foot no-ball",
    "WIDE": "Wide ball",
    "NO_BALL_AND_WIDE": "No-ball and wide",
    "REVIEW": "Umpire review needed",
}


@dataclass
class CheckResult:
    key: str
    label: str
    available: bool
    verdict: str  # NO_BALL | LEGAL | WIDE | NOT_WIDE | UNCERTAIN | UNAVAILABLE
    detail: str
    confidence: float
    evidence: dict = field(default_factory=dict)
    image: Optional[np.ndarray] = None

    @property
    def resolved(self) -> bool:
        return self.verdict not in ("UNCERTAIN", "UNAVAILABLE")

    def to_dict(self) -> dict:
        data = {
            "key": self.key,
            "label": self.label,
            "available": self.available,
            "verdict": self.verdict,
            "detail": self.detail,
            "confidence": round(float(self.confidence), 3),
            "evidence": self.evidence,
        }
        return data


def _confidence(margin: float, uncertainty: float, resolved: bool) -> float:
    if uncertainty <= 1e-9:
        return 0.9 if resolved else 0.0
    ratio = abs(margin) / uncertainty
    if resolved:
        return float(min(0.95, 0.5 + 0.45 * min(1.0, ratio)))
    return float(max(0.0, min(0.49, 0.5 * min(1.0, ratio))))


# --------------------------------------------------------------------- wide
def batter_crease_crossing(
    cal: PitchCalibration,
    samples: Sequence[BallSample],
    max_gap: int,
    max_extrapolate: int,
) -> Optional[dict]:
    """Where the ball passed the striker's crease plane.

    Tries a real measured segment first; if the track ends before the crease
    (the ball is usually hidden by the bat or the batsman) it extrapolates the
    last few samples and flags the result.
    """
    if len(samples) < 2:
        return None

    line = cal.batter.line
    for prev, cur in zip(samples, samples[1:]):
        gap = cur.frame - prev.frame
        if gap <= 0 or gap > max_gap:
            continue
        d0 = float(line[0] * prev.x + line[1] * prev.y + line[2])
        d1 = float(line[0] * cur.x + line[1] * cur.y + line[2])
        if d0 * d1 < 0:
            alpha = d0 / (d0 - d1)
            point = prev.point + (cur.point - prev.point) * alpha
            frame = prev.frame + gap * alpha
            return {
                "method": "measured",
                "frame": int(round(frame)),
                "point": point,
                "radius_px": max(prev.radius_px, cur.radius_px),
                "conf": float(min(prev.conf, cur.conf)),
            }

    tail = samples[-6:]
    if len(tail) < 2:
        return None
    frames = np.array([s.frame for s in tail], dtype=float)
    xs = np.array([s.x for s in tail], dtype=float)
    ys = np.array([s.y for s in tail], dtype=float)
    if np.ptp(frames) <= 0:
        return None
    ax, bx = np.polyfit(frames, xs, 1)
    ay, by = np.polyfit(frames, ys, 1)

    nx, ny, c = cal.batter.line
    last = tail[-1]
    d_last = float(nx * last.x + ny * last.y + c)
    slope = float(nx * ax + ny * ay)
    if d_last == 0 or d_last * slope >= 0:
        return None  # not closing on the crease
    frames_to_cross = -d_last / slope
    if not (0 < frames_to_cross <= max_extrapolate):
        return None
    frame = last.frame + frames_to_cross
    point = np.array([ax * frame + bx, ay * frame + by])
    return {
        "method": "extrapolated",
        "frame": int(round(frame)),
        "point": point,
        "radius_px": last.radius_px,
        "conf": float(0.6 * last.conf),
        "frames_ahead": float(frames_to_cross),
    }


def judge_wide(cal: PitchCalibration, event: DeliveryEvent, settings: UmpireSettings) -> CheckResult:
    width_cm = cal.wide_line_width_cm
    crossing = batter_crease_crossing(
        cal, event.samples, settings.max_cross_gap_frames, settings.max_extrapolate_frames
    )
    if crossing is None:
        return CheckResult(
            key="wide",
            label="Wide ball",
            available=True,
            verdict="UNCERTAIN",
            detail="Ball was not tracked across the striker's crease - no lateral reading",
            confidence=0.0,
            evidence={"method": None},
        )

    point = crossing["point"]
    t = cal.ball_lateral(point)
    extra_px = 2.0 if crossing["method"] == "measured" else 5.0
    t_unc = (crossing["radius_px"] + extra_px) / max(1e-6, cal.batter.length_px) + cal.wide_band_t
    off_limit, leg_limit = cal.wide_limits()

    off_margin_cm = (off_limit - t) * width_cm  # positive => outside off wide line
    leg_margin_cm = (t - leg_limit) * width_cm  # positive => outside leg wide line
    evidence = {
        "method": crossing["method"],
        "frame": crossing["frame"],
        "point": [round(float(point[0]), 1), round(float(point[1]), 1)],
        "t": round(float(t), 4),
        "uncertainty_t": round(float(t_unc), 4),
        "off_limit_t": round(float(off_limit), 4),
        "leg_limit_t": round(float(leg_limit), 4),
        "lateral_cm": round(float(t * width_cm), 1),
        "uncertainty_cm": round(float(t_unc * width_cm), 1),
        "confidence_source": round(crossing["conf"], 3),
    }

    if off_margin_cm - t_unc * width_cm > 0:
        return CheckResult(
            "wide", "Wide ball", True, "WIDE",
            f"Passed {off_margin_cm:.0f} cm outside the off-side wide line",
            _confidence(off_margin_cm, t_unc * width_cm, True), evidence,
        )
    if leg_margin_cm - t_unc * width_cm > 0:
        return CheckResult(
            "wide", "Wide ball", True, "WIDE",
            f"Passed {leg_margin_cm:.0f} cm outside the leg-side wide line",
            _confidence(leg_margin_cm, t_unc * width_cm, True), evidence,
        )
    if abs(off_margin_cm) <= t_unc * width_cm or abs(leg_margin_cm) <= t_unc * width_cm:
        return CheckResult(
            "wide", "Wide ball", True, "UNCERTAIN",
            f"Ball passed on the wide line (+/-{t_unc * width_cm:.0f} cm) - too close to call",
            _confidence(0.0, t_unc * width_cm, False), evidence,
        )
    margin_cm = min(-off_margin_cm, -leg_margin_cm)
    return CheckResult(
        "wide", "Wide ball", True, "NOT_WIDE",
        f"Inside both wide lines ({margin_cm:.0f} cm margin)",
        _confidence(margin_cm, t_unc * width_cm, True), evidence,
    )


# ---------------------------------------------------------------- front foot
def estimate_release_frame(cal: PitchCalibration, event: DeliveryEvent,
                           max_frames: int = 90) -> Optional[dict]:
    """Back-extrapolate the ball track to the bowler's crease.

    The first ball detection is often a metre or two after release, so the
    release moment is estimated rather than assumed to be the first frame.
    """
    if not cal.foot_check_available or len(event.samples) < 2:
        return None
    assert cal.bowler is not None
    tail = event.samples[:6] if len(event.samples) >= 6 else event.samples
    frames = np.array([s.frame for s in tail], dtype=float)
    if np.ptp(frames) <= 0:
        return None
    xs = np.array([s.x for s in tail], dtype=float)
    ys = np.array([s.y for s in tail], dtype=float)
    ax, bx = np.polyfit(frames, xs, 1)
    ay, by = np.polyfit(frames, ys, 1)

    nx, ny, c = cal.bowler.line
    sign = cal.bowler_side_sign
    slope = sign * (nx * ax + ny * ay)
    d_first = sign * (nx * xs[0] + ny * ys[0] + c)
    if abs(slope) < 1e-6:
        return None
    frames_back = d_first / slope
    if frames_back < -2 or frames_back > max_frames:
        return None
    frame = float(frames[0] - frames_back)
    return {"frame": int(round(frame)), "frames_before_first": float(frames_back), "method": "extrapolated"}


def judge_front_foot(
    cal: PitchCalibration,
    event: DeliveryEvent,
    observer: FootObserver,
    settings: UmpireSettings,
) -> CheckResult:
    if not cal.foot_check_available:
        return CheckResult(
            key="front_foot",
            label="Front-foot no-ball",
            available=False,
            verdict="UNAVAILABLE",
            detail="Bowler's crease is not calibrated - the front foot cannot be judged",
            confidence=0.0,
            evidence={"reason": "no_bowler_crease"},
        )

    release = estimate_release_frame(cal, event)
    target_frame = release["frame"] if release else event.release_frame
    record = observer.nearest(target_frame, settings.foot_window_frames)
    evidence = {
        "release_frame": target_frame,
        "release_method": release["method"] if release else "first_detection",
        "frames_before_first_detection": round(release["frames_before_first"], 1) if release else 0.0,
    }
    if record is None:
        return CheckResult(
            "front_foot", "Front-foot no-ball", False, "UNCERTAIN",
            "No observation of the bowler's foot at the release moment",
            0.0, {**evidence, "reason": "no_observation"},
        )

    evidence["observation"] = record.to_dict()
    if not record.available or record.distance_cm is None:
        return CheckResult(
            "front_foot", "Front-foot no-ball", False, "UNCERTAIN",
            record.reason, 0.0, {**evidence, "reason": record.reason},
            image=record.crop,
        )

    # All grounded observations in the window: use the median, and widen the
    # uncertainty by the observed spread so a shaky track cannot produce a call.
    window = [
        r for r in observer.records
        if r.available and r.distance_cm is not None and abs(r.frame - target_frame) <= settings.foot_window_frames
    ]
    distances = [r.distance_cm for r in window if r.distance_cm is not None]
    if not distances:
        return CheckResult(
            "front_foot", "Front-foot no-ball", False, "UNCERTAIN",
            record.reason, 0.0, {**evidence, "reason": record.reason}, image=record.crop,
        )
    distance = float(np.median(distances))
    spread = float(np.percentile(distances, 75) - np.percentile(distances, 25)) if len(distances) > 2 else 0.0
    uncertainty = max(record.uncertainty_cm or 0.0, 0.6 * spread)
    evidence.update({
        "distance_cm": round(distance, 1),
        "uncertainty_cm": round(uncertainty, 1),
        "observations": len(distances),
        "spread_cm": round(spread, 1),
    })

    if distance - uncertainty > 0:
        return CheckResult(
            "front_foot", "Front-foot no-ball", True, "NO_BALL",
            f"Front foot {distance:.0f} cm beyond the crease (+/-{uncertainty:.0f} cm)",
            _confidence(distance, uncertainty, True), evidence, image=record.crop,
        )
    if distance + uncertainty < 0:
        return CheckResult(
            "front_foot", "Front-foot no-ball", True, "LEGAL",
            f"Front foot {abs(distance):.0f} cm behind the crease (+/-{uncertainty:.0f} cm)",
            _confidence(distance, uncertainty, True), evidence, image=record.crop,
        )
    return CheckResult(
        "front_foot", "Front-foot no-ball", True, "UNCERTAIN",
        f"Foot on the crease within +/-{uncertainty:.0f} cm - too close to call",
        _confidence(0.0, uncertainty, False), evidence, image=record.crop,
    )


# ------------------------------------------------------------------- combine
def combine(foot: CheckResult, wide: CheckResult, cal: PitchCalibration,
            settings: UmpireSettings) -> dict:
    violations = []
    if foot.verdict == "NO_BALL":
        violations.append("NO_BALL")
    if wide.verdict == "WIDE":
        violations.append("WIDE")

    if violations == ["NO_BALL", "WIDE"]:
        outcome = "NO_BALL_AND_WIDE"
    elif violations:
        outcome = violations[0]
    elif foot.resolved and wide.resolved:
        outcome = "LEGAL"
    else:
        outcome = "REVIEW"

    used = [c for c in (foot, wide) if c.resolved or c.verdict == "UNCERTAIN"]
    confidence = min((c.confidence for c in used), default=0.0)
    if outcome in ("NO_BALL", "WIDE", "NO_BALL_AND_WIDE"):
        confidence = min(c.confidence for c in (foot, wide) if c.verdict in ("NO_BALL", "WIDE"))

    unresolved = [c.label for c in (foot, wide) if not c.resolved]
    needs_confirmation = bool(
        cal.provisional or outcome == "REVIEW" or confidence < settings.confirm_below or unresolved
    )
    return {
        "outcome": outcome,
        "outcome_label": VERDICT_LABELS[outcome],
        "confidence": round(float(confidence), 3),
        "needs_confirmation": needs_confirmation,
        "provisional": bool(cal.provisional),
        "unresolved": unresolved,
    }


def evaluate_delivery(
    cal: PitchCalibration,
    event: DeliveryEvent,
    observer: FootObserver,
    settings: UmpireSettings,
) -> tuple[dict, dict]:
    """Run every check for one delivery.

    Returns ``(decision, images)`` where ``images`` maps evidence names to
    numpy crops (encoded to JPEG by the caller and never written per frame).
    """
    foot = judge_front_foot(cal, event, observer, settings)
    wide = judge_wide(cal, event, settings)
    summary = combine(foot, wide, cal, settings)

    decision = {
        "delivery": event.number,
        "frame_start": event.release_frame,
        "frame_end": event.last_frame,
        "track": event.to_dict(),
        **summary,
        "checks": [foot.to_dict(), wide.to_dict()],
        "calibration_verified": bool(cal.verified),
    }
    images = {"foot": foot.image}
    if isinstance(event.evidence.get("ball_crop"), np.ndarray):
        images["ball"] = event.evidence["ball_crop"]
    return decision, {k: v for k, v in images.items() if isinstance(v, np.ndarray)}
