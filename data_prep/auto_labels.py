"""Generate offline, unverified labels without writing to Studio's human review store."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

from umpire.annotation_store import source_key
from umpire.ball_search import AdaptiveBallSearch
from umpire.ball_tracking import (
    BallCandidateTracker,
    measure_frame,
    recovery_detector,
    tracking_detector,
)
from umpire.bounce_review import find_bounces
from umpire.clip_decision import decide_clip_bounce, separate_delivery_calls
from umpire.dataset_split import held_out_groups, load_plan
from umpire.detector import FullFrameFallback
from umpire.impact import impact_turn, support_descent
from umpire.learning import ANNOTATIONS, BASE, EXTRA, RECOVERY, RUNS, atomic, read
from umpire.tracklet_linking import link_tracklets, path_id, primary_path
from umpire.video_frames import source_frame_count

VIDEOS = Path("sessions/videos")


def check_split(entries, reserved):
    """Test material must never reach frame decoding, scoring or checkpoint selection here."""
    ownership = {}
    for item in entries:
        role = item["role"]
        if role not in ("train", "val", "test", "diagnostic", "skip"):
            raise ValueError("Unknown source role")
        for key in (item["key"], item["group"]):
            if not key or (key in reserved and role != "test"):
                raise ValueError("Reserved source or group")
            if ownership.setdefault(key, role) != role:
                raise ValueError("Source or recording group appears in different splits")


def checked_sources(root):
    sources = read(root / "plan.json")
    plan = load_plan(ANNOTATIONS)
    reserved = held_out_groups(plan, {s["key"]: s["group"] for s in sources})
    for key, entry in (plan or {}).get("sources", {}).items():
        if entry["role"] == "test":
            reserved.update([key, entry["group"]])
    check_split(sources, reserved)
    for item in sources:
        if item["role"] in ("skip", "test"):
            continue
        path = VIDEOS / item["file"]
        if path.resolve().parent != VIDEOS.resolve() or source_key(path) != item["key"]:
            raise ValueError("Source changed")
        yield item, path


def detector(weights, threshold=0.10):
    return tracking_detector(weights.resolve(), weights.stat().st_mtime_ns, 960, threshold, "0")


def scan(path, cal, model, recovery):
    cap = cv2.VideoCapture(str(path))
    try:
        w, h = int(cap.get(3)), int(cap.get(4))
        fps = float(cap.get(5))
        release = cal.get("release_point") if cal else None
        tracker = BallCandidateTracker(max(2, round(0.15 * fps)), w, release)
        search = AdaptiveBallSearch(model, "any", True, release, recovery)
        rows = []
        while True:
            ok, image = cap.read()
            if not ok:
                break
            row = measure_frame(image, len(rows), search, tracker)
            rows.append(row)
            if len(rows) % 1000 == 0:
                print(path.name[:24], len(rows), flush=True)
        if not rows or len(rows) != source_frame_count(path, int(cap.get(7))):
            raise ValueError(f"Truncated trace for {path}")
        link_tracklets(rows, tracker.confirmed_ids, tracker.displayed_ids, fps, w)
        return rows, fps, w, h
    finally:
        cap.release()


def replay_motion(path, rows):
    """Apply the current short-gap logic when reusing older detector measurements."""
    history = deque(maxlen=12)
    recent = deque(maxlen=18)
    cap = cv2.VideoCapture(str(path))
    try:
        for row in rows:
            ok, image = cap.read()
            if not ok:
                raise ValueError("Missing exposure during motion replay")
            history.append((image, row))
            recent.append(row)
            if row.get("primary_id") is not None:
                support_descent(history)
                event = impact_turn(recent)
                if event:
                    row["fast_rebound"] = event
    finally:
        cap.release()


def traces(root, refresh_saved=False):
    model = recovery = None
    folder = root / "traces"
    folder.mkdir(exist_ok=True)
    for item, path in checked_sources(root):
        dest = folder / (item["key"] + ".json")
        if dest.is_file() and not (refresh_saved and item.get("saved_job")):
            continue
        cal = item.get("calibration")
        if item.get("saved_job"):
            job_id = item["saved_job"]
            job = read(RUNS / (job_id + ".json"))
            if (
                job["source_sha256"] != item["key"]
                or job["start_frame"] != 0
                or job["status"] != "finished"
                or job["model"] != "adaptive"
                or job["checkpoint_sha256"] != source_key(BASE)
            ):
                raise ValueError("Unverified saved run")
            rows = [
                json.loads(s) for s in (RUNS / f"ball_track_{job_id}.tracks.jsonl").read_text().splitlines()
            ]
            cap = cv2.VideoCapture(str(path))
            fps, w, h = cap.get(5), int(cap.get(3)), int(cap.get(4))
            count = source_frame_count(path, int(cap.get(7)))
            cap.release()
            if len(rows) != count or any(i != r["frame"] for i, r in enumerate(rows)):
                raise ValueError(f"Incomplete saved run {path}")
            replay_motion(path, rows)
        else:
            if model is None:
                model = FullFrameFallback(detector(BASE), detector(EXTRA, 0.20))
                recovery = recovery_detector(RECOVERY, "0")
            rows, fps, w, h = scan(path, cal, model, recovery)
        if cal and cal["image_size"] != [w, h]:
            raise ValueError("Wrong camera geometry")
        atomic(
            dest,
            {
                "rows": rows,
                "fps": fps,
                "width": w,
                "height": h,
                "source": item["key"],
                "teacher": source_key(BASE),
            },
        )
        print("traced", path.name[:26], len(rows), sum(primary_path(r) is not None for r in rows), flush=True)


ROUND8 = Path("results/ball_training/round8_20261215/weights/best.pt")


def motion_boxes(rows, width, height):
    """Keep only measured positions inside an established, moving primary track."""
    paths = defaultdict(list)
    for r in rows:
        identity = primary_path(r)
        if identity is None or identity < 0:
            continue
        items = [o for o in r["observations"] if path_id(o) == identity]
        if len(items) != 1 or items[0]["confidence"] < 0.13:
            continue
        o = items[0]
        x, y, a, b = o["box"]
        if not (0 < x < a < width and 0 < y < b < height):
            continue
        if (
            min(a - x, b - y) < 3
            or max(a - x, b - y) > 0.1 * max(width, height)
            or max(a - x, b - y) > 2.8 * min(a - x, b - y)
        ):
            continue
        paths[identity].append((r["frame"], o))
    boxes = []
    for identity, seq in paths.items():
        if len(seq) < 5:
            continue
        for (i, a), (f, b), (j, c) in zip(seq, seq[1:], seq[2:]):
            if f - i > 2 or j - f > 2 or b["confidence"] < 0.22:
                continue
            coords = np.array([o["box"] for o in (a, b, c)])
            dims = coords[:, 2:] - coords[:, :2]
            diameter = np.median(dims.min(axis=1))
            if np.any(dims.max(axis=0) > 2.2 * dims.min(axis=0)):
                continue
            centers = coords[:, :2] + dims / 2
            v = np.diff(centers, axis=0) / np.array([[f - i], [j - f]])
            speeds = np.linalg.norm(v, axis=1)
            if (
                min(speeds) < max(1.0, diameter * 0.12)
                or max(speeds) > diameter * 5
                or np.linalg.norm(centers[2] - centers[0]) < diameter * 0.5
                or max(speeds) > 5 * min(speeds)
            ):
                continue
            boxes.append({"frame": f, "track": identity, "box": b["box"], "confidence": b["confidence"]})
    return sorted(boxes, key=lambda b: b["frame"])


def bounce_labels(rows, cal, fps, width, height):
    events = find_bounces(rows, fps, width)
    args = (cal, events, rows, fps, width, height)
    calls = separate_delivery_calls(*args)
    selected = decide_clip_bounce(*args)
    if selected.get("event_id") and not selected.get("unverified_play") and cal and cal.get("verified"):
        calls.setdefault(selected["event_id"], selected)
    out = []
    for e in events:
        call = calls.get(e["id"], {})
        ok = bool(
            call
            and not call.get("unverified_play")
            and not e.get("likely_false")
            and call.get("status") not in ("location_only", "excluded")
        )
        # A deflection or an unsupported slowdown can be an interesting
        # frame for the box detector without establishing first contact.
        contact = ok and bool(call.get("prediction") or call.get("normalized_pitch_contact") is not None)
        out.append(
            {
                "frame": e["frame"],
                "point": e["point"],
                "track": e["track_id"],
                "interval": e["frame_interval"],
                "method": e["method"],
                "verified": False,
                "delivery_candidate": ok,
                "label": "first_bounce_estimate" if contact else "unresolved_turn",
                "prediction": call.get("prediction") if contact else None,
                "reason": call.get("reason") if ok else "No independent delivery established",
                "uncertainty_px": e.get("contact_uncertainty_px"),
            }
        )
    return out


def overlap(a, b):
    left, top = np.maximum(a[:2], b[:2])
    right, bottom = np.minimum(a[2:], b[2:])
    inter = max(0, right - left) * max(0, bottom - top)
    return float(inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter))


def confirm_box(image, box, verifier):
    """Verify in a flipped crop at a different scale using the earlier checkpoint."""
    x1, y1, x2, y2 = box
    h, w = image.shape[:2]
    side = min(w, h, max(320, int(max(x2 - x1, y2 - y1) * 26)))
    left = int(np.clip((x1 + x2 - side) / 2, 0, w - side))
    top = int(np.clip((y1 + y2 - side) / 2, 0, h - side))
    crop = image[top : top + side, left : left + side]
    found = verifier.detect(cv2.flip(crop, 1), imgsz=640)
    hits = []
    for d in found:
        restored = [left + side - d.x2, top + d.y1, left + side - d.x1, top + d.y2]
        if d.conf >= 0.25 and overlap(box, restored) >= 0.48:
            hits.append((restored, d.conf))
    if len(hits) == 1:
        return hits[0]


def generate(root, refresh_saved=False):
    verifier = None
    summary = []
    for s, path in checked_sources(root):
        key = s["key"]
        if refresh_saved and not s.get("saved_job"):
            summary.append(next(a for a in read(root / "summary.json") if a["key"] == key))
            continue
        trace = read(root / "traces" / (key + ".json"))
        if trace["source"] != key or trace["teacher"] != source_key(BASE):
            raise ValueError("Stale trace")
        rows = trace["rows"]
        width, height = trace["width"], trace["height"]
        boxes = motion_boxes(rows, width, height)
        turns = bounce_labels(rows, s.get("calibration"), trace["fps"], width, height)
        first = [b for b in turns if b["label"] == "first_bounce_estimate"]
        for b in boxes:
            b["verified"] = False
            b["eligible"] = False
        if s["role"] == "train" and not s.get("exclude_samples") and boxes:
            if verifier is None:
                verifier = detector(ROUND8, 0.2)
            cap = cv2.VideoCapture(str(path))
            previous = None
            try:
                candidates = {b["frame"]: b for b in boxes}
                for index in range(max(candidates) + 1):
                    ok, image = cap.read()
                    if not ok:
                        raise ValueError("Missing source exposure")
                    if index in candidates and previous is not None:
                        b = candidates[index]
                        x, y, r, t = map(round, b["box"])
                        change = cv2.absdiff(image[y:t, x:r], previous[y:t, x:r])
                        if np.mean(change) > 6:
                            match = confirm_box(image, b["box"], verifier)
                            if match:
                                alt, confidence = match
                                b.update(
                                    second_box=alt,
                                    second_confidence=confidence,
                                    iou=overlap(b["box"], alt),
                                    eligible=True,
                                )
                    previous = image
            finally:
                cap.release()
        result = {
            "source": key,
            "file": s["file"],
            "role": s["role"],
            "width": width,
            "height": height,
            "fps": trace["fps"],
            "frames": len(rows),
            "teacher": source_key(BASE),
            "verifier": source_key(ROUND8),
            "balls": boxes,
            "bounces": turns,
        }
        atomic(root / "labels" / (key + ".json"), result)
        stat = {
            "file": s["file"],
            "key": key,
            "role": s["role"],
            "frames": len(rows),
            "boxes": len(boxes),
            "eligible": sum(b["eligible"] for b in boxes),
            "first": len(first),
            "unresolved": len(turns) - len(first),
        }
        summary.append(stat)
        print(s["file"][:21], stat["boxes"], stat["eligible"], [e["frame"] for e in first], flush=True)
    atomic(root / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--labels", action="store_true")
    parser.add_argument("--refresh-saved", action="store_true")
    args = parser.parse_args()
    if args.refresh_saved:
        traces(args.output, True)
        generate(args.output, True)
    else:
        (generate if args.labels else traces)(args.output)
