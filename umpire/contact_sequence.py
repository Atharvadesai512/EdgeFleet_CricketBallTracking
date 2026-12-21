"""Small temporal scorer for first contact. Scores are ranking evidence only."""

import json
from functools import lru_cache
from math import exp, hypot, isfinite
from pathlib import Path
from statistics import median

MODEL = Path(__file__).with_name("contact_sequence.json")
VERSION = "contact-sequence-1"
N_FEATURES = 13


@lru_cache(maxsize=1)
def load_model():
    try:
        model = json.loads(MODEL.read_text(encoding="utf-8"))
        weights = model["weights"]
        if (
            model["schema"] == VERSION
            and len(weights) == N_FEATURES
            and all(isfinite(w) and abs(w) < 100 for w in weights)
        ):
            return weights
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return None


def features(window):
    """Three entering steps and two exiting steps, normalized for size and skipped exposures."""
    if len(window) != 6:
        return None
    times = [t for t, _ in window]
    if times[-1] - times[0] > 10:
        return None
    dt = [times[i + 1] - times[i] for i in range(5)]
    if min(dt) < 1 or max(dt) > 4 or max(dt[-2:]) > 2:
        return None
    boxes = [o["box"] for _, o in window]
    sizes = [min(r - l, b - t) for l, t, r, b in boxes]
    scale = median(sizes)
    if min(sizes) < 2 or max(sizes) > 3.5 * min(sizes):
        return None
    x = [(l + r) * 0.5 for l, _, r, _ in boxes]
    y = [(t + b) * 0.5 for _, t, _, b in boxes]
    edge = [o.get("visible_edge") or [None, o["box"][3]] for _, o in window]
    vx = [(x[i + 1] - x[i]) / dt[i] / scale for i in range(5)]
    vy = [(y[i + 1] - y[i]) / dt[i] / scale for i in range(5)]
    if max(hypot(a, b) for a, b in zip(vx, vy)) > 9:
        return None
    impulse = (vy[2] - vy[3]) * 2 / (dt[2] + dt[3])
    incoming = median(vy[:3])
    outgoing = (vy[3] + vy[4]) / 2
    lower_edge = (
        (edge[3][1] - edge[1][1]) / (times[3] - times[1]) - (edge[5][1] - edge[3][1]) / (times[5] - times[3])
    ) / scale
    vector = [
        1.0,
        *vy,
        impulse,
        incoming - outgoing,
        lower_edge,
        abs(vx[2] - vx[3]),
        abs(vx[3] - vx[4]),
        min(incoming, -outgoing),
        min(y[3] - y[1], y[3] - y[5]) / scale,
    ]
    if not all(isfinite(x) for x in vector):
        return None
    return [max(-3.0, min(3.0, value)) for value in vector]


def score(vector, weights):
    logit = sum(w * x for w, x in zip(weights, vector, strict=True))
    return 1 / (1 + exp(-max(-40.0, min(40.0, logit))))


def evidence(window, weights=None):
    weights = load_model() if weights is None else weights
    vector = features(window) if weights is not None else None
    if vector is None:
        return None
    return {
        "score": round(score(vector, weights), 4),
        "frames": [f for f, _ in window],
        "vertical_impulse": round(vector[6], 3),
        "edge_change": round(vector[8], 3),
        "model": VERSION,
    }


def score_contact(points, pivot, weights=None):
    """Read only measurements belonging to this path. A gap is never a training label."""
    for i, (frame, _) in enumerate(points):
        if frame == pivot and i >= 3:
            return evidence(points[i - 3 : i + 3], weights)
    return None


def missing_turn(points, identity):
    """Find an otherwise missed turn. Never authorize a call from the sequence score."""
    weights = load_model()
    if not weights:
        return None
    for i in range(3, len(points) - 2):
        window = points[i - 3 : i + 3]
        vector = features(window)
        if not vector or min(vector[1:4]) < 0.1 or max(vector[4:6]) > -0.06:
            continue
        # Require an impulse, a measured lower-edge reversal, little sideways
        # acceleration and a coherent rise. The fitted score alone is insufficient.
        if (
            vector[6] < 0.3
            or vector[8] < 0.4
            or max(vector[9:11]) > 0.7
            or vector[12] < 0.3
            or score(vector, weights) < 0.9
        ):
            continue
        frame, item = points[i]
        l, t, r, b = item["box"]
        if (
            item["confidence"] < 0.25
            or window[-1][0] - window[0][0] > 8
            or b <= max(window[2][1]["box"][3], window[4][1]["box"][3])
        ):
            continue
        return {
            "track_id": identity,
            "frame": frame,
            "pivot_frame": frame,
            "contact_frame_float": float(frame),
            "frame_interval": [window[2][0], window[4][0]],
            "observed_at_frame": True,
            "point": [(l + r) / 2, b],
            "status": "candidate",
            "method": "sequence-rebound",
            "review_only": True,
            "score": 0.42,
            "_rank": 0.42,
            "contact_uncertainty_px": max(r - l, b - t),
            "evidence_frames": [f for f, _ in window],
            "note": "A six-position sequence suggests a rebound. Check the source frames for actual contact.",
        }
    return None
