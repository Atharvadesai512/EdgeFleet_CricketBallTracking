"""Local measurements near a fast descent. Never create YOLO boxes or labels."""

from __future__ import annotations

import itertools
import math

import cv2
import numpy as np


def _anchor(history, index, box):
    """Estimate the moving ball's colour and contrast from a detector hit."""
    if index < 2:
        return None
    x, y, r, b = map(round, box)
    w, h = r - x, b - y
    if min(w, h) < 6 or max(w, h) > 80 or min(x, y) < 0:
        return None
    roi = np.s_[y + h // 6 : b - h // 6, x + w // 6 : r - w // 6]
    current, prev, older = [history[index - k][0][roi] for k in range(3)]
    if not current.size:
        return None
    diff = cv2.min(cv2.absdiff(current, prev), cv2.absdiff(current, older))
    change = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    count = max(5, change.size // 5)
    cutoff = np.partition(change.ravel(), -count)[-count]
    if cutoff < 14:
        return None
    active = change >= cutoff
    colour = np.median(current[active], axis=0)
    old = np.median(older[active], axis=0)
    channel = int(np.argmax(abs(colour - old)))
    if abs(colour[channel] - old[channel]) < 18:
        return None
    return colour, channel, colour[channel] > old[channel]


def _measure(history, target, size, reference, anchor_index, dy, gap):
    """Require one compact mover matching the observed contrast and colour."""
    colour, channel, brighter = reference
    x, y = target
    rx = round(2.6 * size)
    ry = round(2 * size + min(abs(dy) * gap, 3 * size))
    left, top = max(0, round(x) - rx), max(0, round(y) - ry)
    frame = history[-1][0]
    roi = np.s_[top : round(y) + ry, left : round(x) + rx]
    if left >= frame.shape[1] or top >= frame.shape[0] or min(x, y) <= 0:
        return
    now, previous, older = [history[-k][0][roi] for k in (1, 2, 3)]
    # A cut can hide inside a gap. Compare to the detector exposure too,
    # even after the new background has persisted for several frames.
    if not now.size or cv2.mean(cv2.absdiff(now, previous))[channel] > 32:
        return
    # A nearby player may cross part of the search window. Check how
    # much background stayed in place, independent of the shirt colour.
    diff = cv2.absdiff(now, history[anchor_index][0][roi])
    stable = cv2.inRange(diff, (0, 0, 0), (22, 22, 22))
    if cv2.countNonZero(stable) < stable.size / 3:
        return
    a, b, c = now[..., channel], previous[..., channel], older[..., channel]
    delta = cv2.subtract(a, cv2.max(b, c)) if brighter else cv2.subtract(cv2.min(b, c), a)
    mask = cv2.inRange(now, tuple(colour - 40), tuple(colour + 40))
    mask[delta < 12] = 0
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    if count > 50:
        return
    matches = []
    for i in np.flatnonzero(stats[1:, 4] >= max(8, 0.09 * size**2)) + 1:
        l, t, w, h, area = map(int, stats[i])
        if (
            min(l, t) < 1
            or l + w >= mask.shape[1]
            or t + h >= mask.shape[0]
            or min(w, h) < 0.24 * size
            or max(w, h) > 2.1 * size
            or area < 0.32 * w * h
            or area > 1.8 * size**2
            or max(w, h) > 3 * min(w, h)
        ):
            continue
        u, v = centers[i] + (left, top)
        component = labels == i
        if (
            abs(u - x) > size * (0.65 + 0.18 * gap)
            or abs(v - y) > 0.85 * size + abs(dy) * gap
            or np.mean(delta[component]) < 18
            or np.median(cv2.absdiff(b, c)[component]) > 14
        ):
            continue
        matches.append([round(float(u), 2), round(float(v), 2), w, h])
    if len(matches) == 1:
        return matches[0]


def support_descent(history):
    """Follow a confirmed moving track for a few exposures without steering it."""
    if len(history) < 6:
        return
    row = history[-1][1]
    identity = row["primary_id"]
    if identity is None or identity < 0 or any(o["id"] == identity for o in row["observations"]):
        return
    samples, anchors = [], []
    for i, (_, earlier) in enumerate(history):
        hit = next((o for o in earlier["observations"] if o["id"] == identity), None)
        if hit:
            x, y, r, b = hit["box"]
            anchors.append((i, hit, min(r - x, b - y)))
            samples.append((i, (x + r) / 2, (y + b) / 2))
        elif (spot := earlier.get("impact_spot")) and spot["id"] == identity:
            samples.append((i, *spot["spot"][:2]))
    if len(anchors) < 3 or max(o["confidence"] for _, o, _ in anchors) < 0.23:
        return
    end = len(history) - 1
    a, b, c = anchors[-3:]
    if end - c[0] > 6 or end - samples[-1][0] > 4:
        return
    # A detector hit after a gap may already be on the way up. Use the
    # incoming scale and velocity until two more hits establish the exit.
    if c[0] - b[0] >= 4:
        if len(anchors) >= 4:
            a, b, c = anchors[-4:-1]
        else:
            c = b
    if c[0] - a[0] > 6:
        return
    size = sorted((a[2], b[2], c[2]))[1]
    if not 6 <= size <= 44:
        return
    start, last = a[1]["box"], c[1]["box"]
    vx, vy = [((last[k] + last[k + 2]) - (start[k] + start[k + 2])) / (2 * (c[0] - a[0])) for k in (0, 1)]
    if not 0.32 * size < vy < 3 * size or abs(vx) > 2.5 * size:
        return
    i, x, y = samples[-1]
    gap = end - i
    t, u, v = samples[-2]
    dx, dy = (x - u) / (i - t), (y - v) / (i - t)
    if math.hypot(dx - vx, dy - vy) > max(2 * vy, 1.3 * size):
        return
    target = x + (0.6 * dx + 0.4 * vx) * gap, y + max(0.0, dy) * gap * 0.55
    for k, hit, _ in reversed(anchors[-3:]):
        reference = _anchor(history, k, hit["box"])
        if reference is not None:
            spot = _measure(history, target, size, reference, k, max(vy, dy), gap)
            if (
                spot
                and math.dist(spot[:2], (x, y)) > 0.32 * size
                and not (dy < -0.35 * size and spot[1] > y + 0.5 * size)
                and abs((spot[0] - x) / gap - vx) < max(0.65 * size, 0.7 * abs(vx))
            ):
                row["impact_spot"] = {"id": identity, "spot": spot}
            return


def _contact(samples, identity):
    """Fit the last descent and first rise around a detector interruption.

    A gap is never itself a measurement. Where the turn is hidden, both
    short trajectories must meet inside the gap, within a ball diameter.
    """
    if len(samples) < 6 or not any(s[4] is None for s in samples[-6:]):
        return
    # Use two rising positions for a visible turn. A missing turn needs an
    # additional measurement on the outgoing side to bound extrapolation.
    for n in (2, 3):
        before, after = samples[-n - 4 : -n], samples[-n:]
        if len(before) < 4 or not any(s[4] is not None for s in after):
            continue
        t0, x, y = before[-1][:3]
        dt = after[0][0] - t0
        if (
            dt > (1 if n == 2 else 3)
            or after[-1][0] - before[0][0] > 12
            or after[-1][0] - after[0][0] > (2 if n == 2 else 5)
        ):
            continue
        anchors = [s for s in samples if s[4] is not None and s[0] <= t0]
        if len(anchors) < 3 or max(s[4] for s in anchors) < 0.23 or t0 - anchors[-1][0] > 6:
            continue
        # Partial visibility shrinks a foreground component. Estimate size
        # from the last independent boxes, not from a sliver beside a leg.
        size = sorted(s[3] for s in anchors[-3:])[1]
        if not 5 <= size <= 48 or min(s[3] for s in before + after) < 0.3 * size:
            continue
        if (
            any(b[2] - a[2] < 0.28 * size for a, b in itertools.pairwise(before))
            or after[-1][2] >= after[0][2] - 0.2 * size
        ):
            continue
        points = before + after
        times = np.array([s[0] - t0 for s in points])
        xy = np.array([s[1:3] for s in points])
        gaps = np.diff(times)
        v = np.diff(xy, axis=0) / gaps[:, None]
        if max(gaps[:3]) > 4 or max(gaps[4:]) > 4:
            continue
        # A weak final descent across a gap may already include the rise.
        # Test the earlier hidden turn before accepting a late visible peak.
        if n == 2 and gaps[2] > 1 and v[2, 1] < 0.6 * min(v[:2, 1]):
            continue
        # The lateral component should continue through a bounce, unlike
        # most strikes. Do not join a stationary object or a reversing bat.
        vx = (x - before[0][1]) / -times[0]
        vy = (y - before[0][2]) / -times[0]
        if (
            abs(vx) < 0.22 * size
            or vy < 0.52 * size
            or vy > 3.5 * size
            or min(v[:3, 1]) < 0.3 * vy
            or max(v[:3, 1]) > 1.75 * vy
            or min(v[:, 0] / vx) < 0.38
            or max(v[:, 0] / vx) > 1.95
            or min(v[4:, 1]) < -1.3 * vy
            or max(v[4:, 1]) > 0.12 * size
        ):
            continue
        out = (xy[-1] - xy[4]) / (times[-1] - times[4])
        if not 0.55 < out[0] / vx < 1.8 or out[1] > -0.1 * size:
            continue
        incoming = (xy[3] - xy[1]) / -times[1]
        change = incoming - out
        delta = xy[4] - xy[3] - out * dt
        when = float(delta @ change / (change @ change))
        residual = float(np.linalg.norm(delta - when * change))
        if not -0.4 <= when <= dt + 0.2 or residual > size:
            continue
        when = max(0.0, min(float(dt), when))
        center = (xy[3] + incoming * when + xy[4] + out * (when - dt)) / 2
        point = center + [0, size / 2]
        instant = t0 + when
        frame = round(instant)
        observed = dt == 1
        spread = float(max(size, np.linalg.norm(incoming) * dt * 0.5) + residual)
        # Keep an explicit interval even when a precise subframe fit exists.
        evidence = [s[0] for s in points]
        return {
            "track_id": identity,
            "frame": frame,
            "pivot_frame": frame,
            "point": point.round(2).tolist(),
            "contact_frame_float": round(instant, 3),
            "frame_interval": [t0, t0 + dt],
            "contact_uncertainty_px": round(spread, 2),
            "observed_at_frame": observed,
            "status": "candidate",
            "score": 0.5,
            "review_only": True,
            "method": "motion-supported-rebound",
            "gap_fit": True,
            "evidence_frames": sorted(set(evidence + [s[0] for s in anchors[-3:]])),
            "detector_anchors": [s[0] for s in samples if s[4] is not None and s[0] >= anchors[-3][0]],
            "motion_samples": [[s[0], *s[5]] for s in points if s[4] is None],
            "note": (
                "The ball disappears near the turn. The descending and rising paths meet in the gap."
                if not observed
                else "Local motion and detector positions locate the turn near a tracking gap."
            )
            + " Check for bat contact.",
        }


def interrupted_slowdown(samples, identity):
    """Offer a review frame when a moving streak flattens just before a shot.

    Require a real foreground measurement between the descending boxes and
    two new detector hits. A slowdown alone is never proof of ground contact.
    """
    seq = samples[-6:]
    if (len(seq) != 6 or seq[-1][0] - seq[0][0] != 5 or seq[3][4] is not None
            or any(s[4] is None or s[4] < .2 for s in seq[:3]+seq[4:])):
        return None
    spot = seq[3][5]
    if not spot or spot[3] < 1.2 * spot[2]:
        return None
    size = float(np.median([s[3] for s in seq[:3]+seq[4:]]))
    if size < 4 or min(s[3] for s in seq) < .45*size or max(s[3] for s in seq) > 2*size:
        return None
    xy = np.array([s[1:3] for s in seq])
    dx, dy = np.diff(xy, axis=0).T
    dx *= np.sign(dx[-1])
    descent = float(np.median(dy[:3]))
    if (min(dy[:3]) < .7*size or max(dy[:3]) > 2*min(dy[:3])
            or min(dx) < .12*size or max(dx) > size
            or not .5 < dx[-1]/dx[-2] < 1.75
            or not .5 < dx[-1]/np.mean(dx[:3]) < 2.5
            or not 0 <= dy[-1] < .25*descent
            or not max(dy[-1], .12*size) < dy[-2] < .85*descent):
        return None
    # Intersect the incoming and outgoing vertical fits, retaining both
    # exposure bounds. Keep the marker on a detector frame for inspection.
    fraction = float((dy[-2]-dy[-1])/(descent-dy[-1]))
    pivot = seq[3][0]
    point = xy[3] + [fraction*(xy[4,0]-xy[3,0]), fraction*descent + size/2]
    return dict(track_id=identity, frame=pivot+1, frame_interval=[pivot,pivot+1],
                contact_frame_float=pivot+fraction, point=point.round(2).tolist(),
                contact_uncertainty_px=max(size,descent), observed_at_frame=True,
                status="candidate", method="interrupted-approach", review_only=True, score=.35,
                evidence_frames=[s[0] for s in seq], detector_anchors=[s[0] for s in seq if s[4] is not None],
                motion_samples=[[pivot,*spot]],
                note="A moving streak slowed between detector hits. Check the preceding frame for ground contact and a possible bat strike.")


def impact_turn(rows):
    """Process just the new exposure, using the same evidence live and on replay."""
    current = rows[-1]
    identity = current["primary_id"]
    if (
        identity is None
        or identity < 0
        or len(rows) < 6
        or not any(r.get("impact_spot", {}).get("id") == identity for r in rows)
        or any(r.get("fast_rebound", {}).get("track_id") == identity for r in rows)
    ):
        return
    samples = []
    for row in rows:
        hit = next((o for o in row["observations"] if o["id"] == identity), None)
        if hit:
            x, y, r, b = hit["box"]
            samples.append(
                (row["frame"], (x + r) / 2, (y + b) / 2, min(r - x, b - y), hit["confidence"], None)
            )
        elif (spot := row.get("impact_spot")) and spot["id"] == identity:
            x, y, w, h = spot["spot"]
            samples.append((row["frame"], x, y, min(w, h), None, spot["spot"]))
    # Leave ordinary uninterrupted turns to the measured seven-box fit.
    if (
        len(samples) >= 6
        and samples[-1][0] == current["frame"]
        and not (
            all(s[4] is not None for s in samples[-3:])
            and samples[-1][0] - samples[-3][0] == 2
            and samples[-1][0] - samples[-6][0] <= 5
        )
    ):
        return _contact(samples, identity) or interrupted_slowdown(samples, identity)
