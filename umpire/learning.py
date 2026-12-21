"""Versioned Adaptive profiles. No training or filesystem lookups per frame."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from uuid import uuid4

from .annotation_store import source_key

ROOT = Path("results/continuous_learning")
BASE = Path("results/transfer_trial_01/run/weights/best.pt")
EXTRA = Path("results/camera_views_01/run/weights/best.pt")
RECOVERY = Path("models/yolo26s.pt")
RUNS = Path("sessions/tracking_runs")
ANNOTATIONS = Path("datasets/ball_annotations")
RATINGS = Path("sessions/tracking_feedback")


def read(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+"."+uuid4().hex+".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def revision():
    """Watch only review inputs. Running inference cannot schedule training."""
    paths = [*RUNS.glob("*.bounce_overrides.json"), *RATINGS.glob("*.json"),
             ANNOTATIONS/"annotations.jsonl", ANNOTATIONS/"split_plan.json"]
    digest = hashlib.sha256(b"feedback-v3-verified")
    for path in sorted(paths):
        if path.is_file():
            s = path.stat()
            digest.update(f"{path}:{s.st_size}:{s.st_mtime_ns}".encode())
    return digest.hexdigest()


def missed_frames(trace, fps, *, events=(), calibration=None, verified=()):
    """Seek to difficult source frames after a run. Never assign a box or an empty label."""
    from .flight_contact import missing_rebounds

    with trace.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows or fps <= 0:
        return []
    previous, gaps = {}, []
    verified = set(verified)
    for row in rows:
        current = row["frame"]
        event = row.get("bridge_turn")
        if event and event.get("short_exit"):
            gaps.append((1, 0, current, "Rebound cut short"))
        elif event:
            for sample in reversed(event["motion_samples"]):
                gaps.append((0, event["frame"]-sample[0], sample[0], "Before possible bounce"))
        identity = row.get("primary_path_id", row.get("primary_id"))
        if identity is None:
            continue
        item = next((o for o in row.get("observations", [])
                     if o.get("path_id", o.get("id")) == identity), None)
        if not item:
            if row.get("bridge_spot") or row.get("impact_spot"):
                gaps.append((2, 0, current, "Lost on descent"))
            continue
        last = previous.get(identity)
        if last is not None and 1 < current-last <= max(3, round(.2*fps)):
            gaps.append((3, last-current, last+1, None))
        previous[identity] = current
    for lost in missing_rebounds(rows, events, fps, calibration):
        gaps.append((1, 0, lost["last_frame"]+1, "No rebound tracked"))
    result = []
    for _, _, frame, reason in sorted(gaps):
        if frame in verified or not rows[0]["frame"] <= frame <= rows[-1]["frame"]:
            continue
        if any(abs(gap["frame"]-frame) < .35*fps for gap in result):
            continue
        entry = dict(frame=frame, time_s=frame/fps)
        if reason:
            entry["reason"] = reason
        result.append(entry)
        if len(result) == 8:
            break
    return result


def active_profile():
    """Pin this pair for a whole run. Missing or damaged profiles fail closed."""
    try:
        key = read(ROOT/"active.json", {}).get("version", "")
        if re.fullmatch("[a-f0-9]{32}", key):
            profile = read(ROOT/key/"profile.json")
            if (profile["version"] == key and profile["passed"] is True
                    and profile["base"] == source_key(BASE)
                    and profile["specialist"] == source_key(EXTRA)
                    and profile["recovery"] == source_key(RECOVERY)):
                weights = ROOT/key/"best.pt"
                if source_key(weights) == profile["digest"] and valid_filter(profile["filter"]):
                    return weights.resolve(), profile
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        pass
    return BASE.resolve(), {"version": "baseline", "filter": None, "validation_groups": []}


METHODS = ("measured-descent-rebound", "sparse-measured-turn", "short-rebound",
           "projected-slowdown", "replay-turn", "interrupted-rebound", "edge-turn",
           "terminal-reversal", "spatial-reversal", "interrupted-approach")


def features(event):
    """No frame number, video identity, pitch coordinate or decision as input."""
    lo, hi = event.get("frame_interval", [0, 0])
    size = max(1., event.get("spatial_floor_px", 1.))
    return [1., float(event.get("score", 0)), min(1., (hi-lo)/3),
            float(bool(event.get("observed_at_frame"))), float(bool(event.get("point_method"))),
            min(1., event.get("fit_uncertainty_px", 0.)/size),
            min(1., event.get("pivot_residual_px", 0.)/size),
            *[float(event.get("method") == name) for name in METHODS]]


def valid_filter(weights):
    return weights is None or (isinstance(weights, list) and len(weights) == len(features({}))
                               and all(math.isfinite(x) and abs(x) < 100 for x in weights))


def flag_unlikely(events, weights):
    """A learned veto can request review, never confirm a delivery."""
    if weights is None:
        return
    for event in events:
        score = sum(w*x for w, x in zip(weights, features(event)))
        event["review_score"] = round(1/(1+math.exp(-max(-40., score))), 4)
        if score < -1.:
            event["likely_false"] = True
