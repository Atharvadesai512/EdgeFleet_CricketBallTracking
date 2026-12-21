"""Local motion measurements for short detector interruptions, independent of model training."""

from __future__ import annotations

import math
from itertools import pairwise
from statistics import median
from typing import NamedTuple

import cv2
import numpy as np


class Hit(NamedTuple):
    frame: int
    x: float
    y: float
    size: float
    identity: int
    confidence: float


def _hit(row, identity):
    if identity is None:
        return None
    for o in row["observations"]:
        if o["id"] == identity:
            l, t, r, b = o["box"]
            return Hit(row["frame"], (l + r) / 2, (t + b) / 2, min(r - l, b - t), identity, o["confidence"])


def _approach(history, stop, identity):
    """A change from the weak track to the ordinary one can split the approach."""
    hits = []
    for _, row in reversed(history):
        if row["frame"] >= stop:
            continue
        if stop - row["frame"] > 11:
            break
        owner = row["primary_id"]
        hit = _hit(row, identity)
        if hit is None and owner is not None and owner < 0:
            hit = _hit(row, owner)
        if hit is None and owner is not None and _hit(row, owner):
            break  # Do not borrow a competing full-confidence track.
        if hit is not None:
            if hits and hits[-1].frame - hit.frame > 2:
                break
            hits.append(hit)
            if len(hits) == 3:
                break
    if len(hits) < 3:
        return
    a, b, c = reversed(hits)
    if len({identity, a.identity, b.identity, c.identity}) > 2:
        return
    size = median([a.size, b.size, c.size])
    if (
        not 4 <= size <= 36
        or min(a.size, b.size, c.size) < 0.5 * size
        or max(a.size, b.size, c.size) > 2 * size
    ):
        return
    vx = (c.x - a.x) / (c.frame - a.frame)
    vy = (c.y - a.y) / (c.frame - a.frame)
    if not 0.35 * size <= vy <= 3.5 * size or abs(vx) > 3 * size:
        return
    for p, q in ((a, b), (b, c)):
        dt = q.frame - p.frame
        if (q.y - p.y) / dt < 0.2 * size or abs((q.x - p.x) / dt - vx) > max(0.48 * size, 0.5 * abs(vx)):
            return
    return (a, b, c), size, vx, vy


def _spot(images, target, size, rx, ry, *, bounded):
    """Require a single moving component in a small corridor with a quiet background."""
    x, y = target
    left, top = round(x - rx - size), round(y - ry - size)
    right, bottom = round(x + rx + size), round(y + ry + size)
    if left < 0 or top < 0 or right > images[0].shape[1] or bottom > images[0].shape[0]:
        return
    now, before, other = (im[top:bottom, left:right] for im in images)
    da, db = cv2.absdiff(now, before), cv2.absdiff(now, other)
    if max(cv2.mean(da)[:3]) > 27 or max(cv2.mean(db)[:3]) > 27:
        return
    change = cv2.min(da, db)
    if bounded:
        # Preserve faint correlated colour changes on low-contrast turf.
        delta = np.linalg.norm(change.astype(np.float32), axis=2)
    else:
        delta = change.max(axis=2)
    delta = cv2.GaussianBlur(delta, (3, 3), 0)
    mask = cv2.inRange(delta, 10 if bounded else 16, 255)
    if cv2.countNonZero(mask) > 0.21 * mask.size:
        return
    if not bounded and cv2.countNonZero(cv2.inRange(da.max(axis=2), 24, 255)) > 0.13 * mask.size:
        return  # A moving player can mask most of the local background.
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    if count > 35:
        return
    result = None
    for label in range(1, count):
        l, t, w, h, area = map(int, stats[label])
        if (
            not l
            or not t
            or l + w >= mask.shape[1]
            or t + h >= mask.shape[0]
            or min(w, h) < max(3, 0.3 * size)
            or max(w, h) > 2.5 * size
            or max(w, h) > 3 * min(w, h)
            or area < max(10, 0.12 * size * size, 0.32 * w * h)
        ):
            continue
        cx, cy = centers[label]
        u, v = float(cx + left), float(cy + top)
        if abs(u - x) > rx or abs(v - y) > ry:
            continue
        region = np.s_[t : t + h, l : l + w]
        if delta[region][labels[region] == label].max() < (13 if bounded else 26):
            continue
        if result is not None:
            return
        result = [round(u, 2), round(v, 2), w, h]
    return result


def follow_gap(history):
    """Causal display only. Stop within two frames of a descending primary measurement."""
    frame, row = history[-1]
    identity = row["primary_id"]
    if (
        identity is None
        or identity < 0
        or len(history) < 5
        or row.get("impact_spot")
        or row.get("flight")
        or _hit(row, identity) is not None
    ):
        return
    approach = _approach(history, row["frame"], identity)
    if not approach:
        return
    hits, size, vx, vy = approach
    last = hits[-1]
    dt = row["frame"] - last.frame
    if dt > 2 or last.identity != identity or max(h.confidence for h in hits) < 0.18:
        return
    target = (last.x + vx * dt, last.y + vy * dt)
    spot = _spot(
        (frame, history[-2][0], history[-3][0]),
        target,
        size,
        0.7 * size + 0.22 * abs(vx) * dt,
        0.65 * size + 0.55 * vy * dt,
        bounded=False,
    )
    if spot and spot[1] - last.y > 0.22 * size * dt:
        row["bridge_spot"] = {"id": identity, "spot": spot}


def _short_exit(history, identity):
    """A shot can end the track after just one rising measurement.

    Require uninterrupted descent and agreement between box motion and
    foreground motion on both sides of the peak. This only requests review.
    """
    window = list(history)[-7:]
    hits = [_hit(row, identity) for _, row in window[1:-1]]
    if not all(hits):
        return
    a, b, c, peak, exit_hit = hits
    size = median(h.size for h in hits)
    if (
        not 4 <= size <= 36
        or min(h.size for h in hits) < 0.6 * size
        or max(h.size for h in hits) > 1.7 * size
        or min(peak.confidence, exit_hit.confidence) < 0.4
        or min(h.confidence for h in hits) < 0.12
    ):
        return
    vx = (peak.x - a.x) / 3
    if not 0.35 * size < abs(vx) < 2.5 * size:
        return
    if any(not 0.45 < (q.x - p.x) / vx < 1.8 for p, q in pairwise(hits)):
        return
    if (
        min(b.y - a.y, c.y - b.y) < 0.65 * size
        or not 0.3 * size < peak.y - c.y < 2.5 * size
        or not 0.18 * size < peak.y - exit_hit.y < 1.4 * size
    ):
        return
    samples = []
    for i, h in enumerate(hits, 1):
        images = (window[i][0], window[i - 1][0], window[i + 1][0])
        spot = _spot(images, (h.x, h.y), h.size, 0.5 * h.size, 0.55 * h.size, bounded=True)
        if not spot or abs(spot[0] - h.x) > 0.35 * size or abs(spot[1] - h.y) > 0.35 * size:
            return
        samples.append([h.frame, *spot])
    step = [q[2] - p[2] for p, q in pairwise(samples)]
    if min(step[:3]) < 0.35 * size or step[-1] > -0.15 * size:
        return
    f = peak.frame
    return {
        "track_id": identity,
        "frame": f,
        "pivot_frame": f,
        "contact_frame_float": float(f),
        "frame_interval": [f - 1, f + 1],
        "point": [round(peak.x, 2), round(peak.y + peak.size / 2, 2)],
        "observed_at_frame": True,
        "contact_uncertainty_px": round(max(size, abs(vx)), 2),
        "score": 0.38,
        "status": "candidate",
        "method": "motion-supported-rebound",
        "review_only": True,
        "short_exit": True,
        "motion_samples": samples,
        "evidence_frames": [h.frame for h in hits],
        "note": "The ball rose for one frame before tracking stopped. Check for a bounce or a deflection.",
    }


def recover_turn(history):
    """Corroborate a resumed track with source pixels between descent and rebound.

    After a dropout require three exit detections. For an interrupted
    exit require five consecutive detections with independent pixel support.
    """
    row = history[-1][1]
    identity = row["primary_id"]
    if identity is None or identity < 0 or len(history) < 7:
        return
    c = _hit(row, identity)
    if not c:
        if not _hit(history[-2][1], identity) or any(
            r.get("fast_rebound") or r.get("bridge_turn") for _, r in history
        ):
            return
        return _short_exit(history, identity)
    b = _hit(history[-2][1], identity)
    if not b or c.y >= b.y:
        return
    a = _hit(history[-3][1], identity)
    if not a or b.y >= a.y or max(h.confidence for h in (a, b, c)) < 0.3:
        return
    if any(r.get("fast_rebound") or r.get("bridge_turn") for _, r in history):
        return
    approach = _approach(history, a.frame, identity)
    if not approach:
        return
    incoming, size, vx, vy = approach
    last = incoming[-1]
    dt = a.frame - last.frame
    if not 2 <= dt <= 5 or max(h.confidence for h in incoming) < 0.15:
        return
    if (
        min(a.size, b.size, c.size) < 0.55 * size
        or max(a.size, b.size, c.size) > 2.8 * size
        or min(a.y - b.y, b.y - c.y) < 0.12 * size
        or a.y - c.y < 0.55 * size
    ):
        return
    dx, dy = (a.x - last.x) / dt, (a.y - last.y) / dt
    exit_x = (c.x - a.x) / 2
    if (
        not 0.45 * vy < dy < 3.4 * vy
        or a.y - last.y < 1.2 * size
        or abs(dx - vx) > max(0.65 * size, abs(vx))
        or abs(c.x - 2 * b.x + a.x) > size
        or a.y - c.y > 3.2 * dy
    ):
        return
    # A camera aligned with the flight can have almost no lateral motion.
    # In that case insist on a single ID and a narrow horizontal corridor.
    axial = abs(dx) < 0.16 * size
    if axial:
        if any(h.identity != identity or abs(h.x - a.x) > 0.6 * size for h in (*incoming, b, c)):
            return
    elif (
        not 0.35 < exit_x / dx < 2.6
        or (abs(vx) > 0.15 * size and vx * dx <= 0)
        or min((b.x - a.x) / dx, (c.x - b.x) / dx) < 0.22
    ):
        return
    # Recheck even when the primary ID stayed constant. Crossing a cut or
    # a camera pan invalidates an otherwise plausible geometric fit.
    images = list(history)
    previous = None
    for image, _ in images[-3 - dt :]:
        sample = cv2.resize(image, (32, 18), interpolation=cv2.INTER_NEAREST)
        if previous is not None and max(cv2.mean(cv2.absdiff(sample, previous))[:3]) > 24:
            return
        previous = sample
    samples = []
    for j in range(1, dt):
        k = len(images) - 3 - dt + j
        target = (last.x + dx * j, last.y + dy * j)
        ry = max(0.8 * size, 0.48 * dy * min(j, dt - j) + 0.32 * size)
        spot = _spot(
            (images[k][0], images[k - 1][0], images[k + 1][0]), target, size, 0.85 * size, ry, bounded=True
        )
        if spot and last.y < spot[1] < a.y and (not samples or samples[-1][2] < spot[1]):
            samples.append([last.frame + j, *spot])
    if len(samples) < (dt - 1 if axial else dt // 2):
        return
    # Require support near the turn, not just at release.
    if a.frame - samples[-1][0] > 2:
        return
    radius = median([a.size, b.size, c.size]) / 2
    first = a.frame
    spread = max(2 * radius, math.hypot(dx, dy) * (first - samples[-1][0]))
    return {
        "track_id": identity,
        "frame": first,
        "pivot_frame": first,
        "contact_frame_float": float(first),
        "frame_interval": [samples[-1][0], first + 1],
        "point": [round(a.x, 2), round(a.y + radius, 2)],
        "observed_at_frame": True,
        "contact_uncertainty_px": round(spread, 2),
        "score": 0.43,
        "status": "candidate",
        "method": "motion-supported-rebound",
        "review_only": True,
        "bridged": True,
        "detector_anchors": [h.frame for h in (*incoming, a, b, c)],
        "motion_samples": samples,
        "evidence_frames": [h.frame for h in incoming] + [s[0] for s in samples] + [first, b.frame, c.frame],
        "note": "A moving ball crosses a short gap before two rising detections. Check the first contact and rule out a deflection.",
    }
