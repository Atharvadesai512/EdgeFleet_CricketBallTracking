"""Paired replays of the incumbent and challenger on whole held-out sources."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter

import cv2
import numpy as np

from umpire.annotation_store import FrameReader, source_key
from umpire.ball_appearance import rejection_reason
from umpire.ball_search import AdaptiveBallSearch, recover_track_ends, recover_track_onsets
from umpire.ball_tracking import BallCandidateTracker, measure_frame, recovery_detector, tracking_detector
from umpire.bounce_review import find_bounces
from umpire.clip_decision import decide_clip_bounce, separate_delivery_calls
from umpire.detector import FullFrameFallback
from umpire.learning import EXTRA, RECOVERY, RUNS, read
from umpire.live import resolve_video
from umpire.online_bounce import OnlineBounce
from umpire.tracklet_linking import link_trace, path_id, primary_path
from umpire.video_frames import advance_source_frames


def blockers(snapshot, profile, change_detector):
    c = Counter(snapshot["counts"])
    val = [s for s in snapshot["sources"] if s["role"] == "val"]
    train = [s for s in snapshot["sources"] if s["role"] == "train"]
    groups = {s["group"] for s in val if any(clip["contacts"] for clip in s["clips"])}
    reasons = []
    if snapshot["issues"]:
        reasons.append("Some feedback could not be verified")
    if len({s["group"] for s in train if s["clips"] or s["labels"]}) < 2:
        reasons.append("Need two training groups")
    if len(groups) < 2 or not groups.difference(profile["validation_groups"]):
        reasons.append("Need two validation groups including new footage")
    if c["val_confirmed"] < 10 or c["val_rejected"] < 5:
        reasons.append("Need 10 confirmed and 5 rejected validation contacts")
    if change_detector and (c["val_ball"] < 12 or c["val_empty"] < 8):
        reasons.append("Need 12 ball boxes and 8 empty validation frames")
    if (set(profile.get("training_groups", [])).intersection(s["group"] for s in val)
            or set(profile.get("training_keys", [])).intersection(s["key"] for s in val)):
        reasons.append("A validation group was previously trained on")
    if set(profile["validation_groups"]).intersection(s["group"] for s in train):
        reasons.append("A previous validation group was moved to training")
    return reasons


def gate(old, new):
    """Strict paired floors. More referrals cannot stand in for more correct calls."""
    reasons, gains = [], []
    if old.keys() != new.keys() or not old:
        return ["Incomplete paired evaluation"]
    for key, before in old.items():
        after = new[key]
        if not np.isfinite([before, after]).all():
            reasons.append(f"Invalid metric {key}")
        elif "_unverified_" in key and before != after:
            reasons.append("Unverified calls changed")
        elif after > before:  # All stored metrics are costs.
            reasons.append(f"{key} increased from {before} to {after}")
        elif after < before and not key.endswith("_ms"):
            gains.append(key)
    if not gains:
        reasons.append("No strict accuracy improvement")
    return reasons


def detector_for(weights, device, live):
    main = tracking_detector(weights, weights.stat().st_mtime_ns, 960, .10, device, live=live)
    if not live:
        extra = EXTRA.resolve()
        main = FullFrameFallback(main, tracking_detector(extra, extra.stat().st_mtime_ns, 960, .20, device))
    return main


def measure_boxes(cost, detector, source, path, check):
    reader = FrameReader()
    try:
        for label in source["labels"]:
            check()
            image = reader.read(path, label["frame"])
            boxes = [b for b in detector.detect(image) if not rejection_reason(image, b, "any")]
            if label["kind"] == "no_ball":
                cost["empty_false_boxes"] += len(boxes)
                continue
            xy = np.asarray(label["box"])
            center, extent = (xy[2:]+xy[:2])/2, (xy[2:]-xy[:2])/2+4
            errors = [np.linalg.norm(b.center-center) for b in boxes if np.all(abs(b.center-center) <= extent)]
            cost["ball_misses"] += int(not errors)
            cost["extra_boxes"] += len(boxes)-int(bool(errors))
            cost["ball_error"] += min(errors, default=np.linalg.norm(extent))/np.linalg.norm(extent)
    finally:
        reader.close()


def score_primary_track(cost, labels, rows):
    """Protect the actual displayed detector path as well as raw YOLO recall.

    A checkpoint swap can disable its old motion scorer. Never credit an
    interpolated position or an unused proposal for a visible reference ball.
    """
    truth = {label["frame"]: label for label in labels if not label.get("weak")}
    for row in rows:
        label = truth.get(row["frame"])
        if label is None:
            continue
        identity = primary_path(row)
        boxes = [item["box"] for item in row["observations"]
                 if identity is not None and path_id(item) == identity]
        if label["kind"] == "no_ball":
            cost["track_false_on_empty"] += len(boxes)
            continue
        left, top, right, bottom = label["box"]
        hit = any(left-4 <= (l+r)/2 <= right+4 and top-4 <= (t+b)/2 <= bottom+4
                  for l, t, r, b in boxes)
        cost["track_misses"] += int(not hit)
        cost["track_wrong_boxes"] += len(boxes)-int(hit)


def score_contacts(cost, labels, events, calls, width):
    # Score only labeled contacts. Unmarked turns aren't ground truth negatives.
    for label in labels:
        frame = label["frame"]
        close = [e for e in events if abs(e["frame"]-frame) <= 1]
        if label["rejected"]:
            cost["false_turns"] += int(bool(close))
            cost["false_calls"] += sum(c["outcome"] != "REVIEW" and abs(c["frame"]-frame) <= 1 for c in calls)
            cost["false_predictions"] += sum(bool(c.get("prediction")) and abs(c["frame"]-frame) <= 1
                                             for c in calls)
            continue
        error = min((float(np.linalg.norm(np.subtract(e["point"], label["point"])))
                     for e in close), default=width)
        cost["missed_contacts"] += int(not close)
        cost["contact_error"] += error/width
        cost["timing_error"] += min((abs(e["frame"]-frame) for e in close), default=2)
        selected = next((c for c in calls if abs(c["frame"]-frame) <= 1), None)
        cost["first_choice_misses"] += int(selected is None)
        expected = label.get("verdict")
        outcome = selected["outcome"] if selected else "REVIEW"
        prediction = (selected.get("prediction") or {}).get("outcome") if selected else None
        if expected:
            cost["wrong_decisions"] += int(outcome not in ("REVIEW", expected))
            cost["missed_decisions"] += int(outcome != expected)
            cost["wrong_predictions"] += int(prediction not in (None, expected))
            cost["missed_predictions"] += int(prediction != expected)
        else:
            # Unverified outcomes never count as improvements.
            cost[f"{frame}_unverified_fair"] += int(outcome == "LEGAL")
            cost[f"{frame}_unverified_no_ball"] += int(outcome in ("NO_BALL", "NO-BALL"))
            cost[f"{frame}_unverified_prediction"] += {None: 0, "LEGAL": 1, "NO_BALL": 2}[prediction]


def replay(path, source, clip, detector, recovery, weights, live, times, check, costs):
    """Match Studio's tracker, including the offline recovery and linking passes."""
    w, h, fps = source["width"], source["height"], source["fps"]
    job = read(RUNS/(clip["job"]+".json"))
    cal = job.get("calibration")
    release = (cal or {}).get("release_point")
    search = AdaptiveBallSearch(detector, "any", True, release, recovery)
    tracker = BallCandidateTracker(max(2, round(.15*fps)), w, release)
    online = OnlineBounce(cal, fps, w, h, weights)
    rows, calls = [], []
    cap = cv2.VideoCapture(str(path))
    try:
        if clip["start"]:
            advance_source_frames(cap, 0, clip["start"])
        for i in range(clip["start"], clip["end"]):
            check()
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Incomplete validation recording")
            start = perf_counter()
            row = measure_frame(frame, i, search, tracker)
            contact = online.update(row)
            if contact and not contact["unverified_play"]:
                calls.append(contact)
            elif live:
                online.interrupted()
            if i-clip["start"] >= 5:
                times.append(1000*(perf_counter()-start))
            rows.append(row)
    finally:
        cap.release()
    if live:
        score_primary_track(costs, source["labels"], rows)
        return calls, calls
    with TemporaryDirectory() as folder:
        trace = Path(folder)/"trial.tracks.jsonl"
        trace.write_text("".join(json.dumps(r)+"\n" for r in rows))
        cancelled = Event()
        check()
        recover_track_onsets(path, trace, search, tracker.displayed_ids, fps, cancelled)
        visible, _ = link_trace(trace, tracker.confirmed_ids, tracker.displayed_ids, fps, w)
        check()
        recover_track_ends(path, trace, search, visible, fps, cancelled)
        rows = [json.loads(s) for s in trace.read_text().splitlines()]
    score_primary_track(costs, source["labels"], rows)
    events = find_bounces(rows, fps, w, review_filter=weights)
    retained = [e for e in events if not e.get("likely_false")]
    decisions = separate_delivery_calls(cal, events, rows, fps, w, h)
    if not decisions:
        decision = decide_clip_bounce(cal, events, rows, fps, w, h)
        decisions = {decision.get("event_id"): decision}
    calls = [dict(e, outcome=decisions[e["id"]]["outcome"], prediction=decisions[e["id"]].get("prediction"))
             for e in retained if e["id"] in decisions]
    return retained, calls


def evaluate(settings, snapshot, checkpoint, weights, check):
    metrics = {}
    for live in (False, True):
        detector = detector_for(checkpoint, settings.device, live)
        recovery = recovery_detector(RECOVERY, settings.device, live=live)
        blank = np.zeros((416, 416, 3), dtype=np.uint8)
        detector.detect(blank, imgsz=416)
        recovery.detect(blank)
        times = []
        prefix = "live" if live else "clip"
        for source in snapshot["sources"]:
            if source["role"] != "val":
                continue
            path = resolve_video(settings, source["video_id"])
            if source_key(path) != source["key"]:
                raise ValueError("Validation video changed")
            costs = Counter()
            measure_boxes(costs, detector, source, path, check)
            for clip in source["clips"]:
                if clip["contacts"]:
                    events, calls = replay(path, source, clip, detector, recovery, weights, live, times, check, costs)
                    score_contacts(costs, clip["contacts"], events, calls, source["width"])
            metrics.update({f"{prefix}_{source['key'][:10]}_{k}": round(float(v), 5)
                            for k, v in costs.items()})
        if len(times) < 100:
            raise ValueError("Too few measured frames for latency comparison")
        for p in (50, 95):
            metrics[f"{prefix}_p{p}_ms"] = round(float(np.percentile(times, p)), 3)
    return metrics
