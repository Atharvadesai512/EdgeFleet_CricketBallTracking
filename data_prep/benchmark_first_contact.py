"""Compare automatic detector and first-contact results on local reference videos.

Use a fresh output directory for each checkpoint. Only source paths, time
windows and saved camera calibrations are inputs to tracking. The reference
frames and pixel coordinates are read for scoring after tracking.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from data_prep.compare_local_candidate import score
from umpire.ball_search import AdaptiveBallSearch
from umpire.ball_tracking import BallCandidateTracker, measure_frame, recovery_detector, tracking_detector
from umpire.bounce_review import find_bounces
from umpire.clip_decision import decide_clip_bounce
from umpire.detector import FullFrameFallback


def reference_windows(root):
    evaluation = root / "results/evaluation"
    primary = json.loads((evaluation / "underarm_first_bounce.json").read_text())["deliveries"]
    seen = set()
    for row in primary:
        seen.add((row["video"], row["reference_frame"]))
        yield dict(group="development", video=row["video"], start=row["start"], end=row["end_exclusive"],
                   frame=row["reference_frame"], point=row["reference_point_px"], verdict=row["reference_verdict"])
    other = evaluation / "model_training_evidence/manual_verification/verified_contact_references.csv"
    with other.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            frame = int(row["first_bounce_frame"])
            if (row["video"], frame) in seen:
                continue
            seen.add((row["video"], frame))
            yield dict(group="additional", video=row["video"], start=int(row["start_frame"]),
                       end=int(row["end_exclusive"]), frame=frame, point=json.loads(row["first_bounce_xy"]),
                       verdict=row["verified_label"].replace("_", "-"))


def track(root, video, start, end, detector, recovery):
    for path in sorted((root / "calibration").glob(f"midline_{Path(video).stem}_*.json")):
        cal = json.loads(path.read_text())
        if cal.get("verified") and not cal["video"].startswith("upload:") and Path(cal["video"]).name == video:
            break
    else:
        raise ValueError(f"Missing calibration for {video}")
    cap = cv2.VideoCapture(str(root/cal["video"]))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        width, height = cal["image_size"]
        tracker = BallCandidateTracker(max(2, round(.15*fps)), width, cal["release_point"])
        search = AdaptiveBallSearch(detector, "any", True, cal["release_point"], recovery)
        rows = []
        for index in range(start, end):
            ok, image = cap.read()
            if not ok or image.shape[:2] != (height, width):
                raise ValueError(f"Invalid source frame {index} of {video}")
            rows.append(measure_frame(image, index, search, tracker))
        return dict(rows=rows, fps=fps, calibration=cal)
    finally:
        cap.release()


def evaluate(data, reference):
    rows, fps, cal = data["rows"], data["fps"], data["calibration"]
    width, height = cal["image_size"]
    events = find_bounces(rows, fps, width)
    decision = decide_clip_bounce(cal, events, rows, fps, width, height)
    chosen = next((e for e in events if e["id"] == decision.get("event_id")), None)
    expected = reference["frame"]
    hit = bool(chosen and expected is not None and abs(chosen["frame"]-expected) <= 1)
    distance = float(np.linalg.norm(np.subtract(chosen["point"], reference["point"]))) if hit else None
    return dict(**reference, candidates=[e["frame"] for e in events], selected=chosen and chosen["frame"],
                method=chosen and chosen["method"], point_method=chosen and chosen.get("point_method"),
                selected_point=chosen and chosen["point"], hit=hit, distance_px=distance,
                outcome=decision["outcome"], prediction=decision.get("prediction"), reason=decision["reason"])


def compare_location(data, reference):
    """Keep the detections and decision logic fixed for the edge comparison."""
    result = evaluate(data, reference)
    boxes = deepcopy(data)
    for row in boxes["rows"]:
        for item in row["observations"]:
            item.pop("visible_edge", None)
    original = evaluate(boxes, reference)
    result["box_only_error_px"] = original["distance_px"]
    return result


def summarize(results):
    distances = [r["distance_px"] for r in results if r["hit"]]
    paired = [r for r in results if r["hit"] and r.get("box_only_error_px") is not None]
    estimates = [r for r in results if r.get("prediction")]
    labeled = [r for r in estimates if r["verdict"].replace("-", "_") in ("LEGAL", "NO_BALL")]
    return dict(windows=len(results), labeled=sum(r["frame"] is not None for r in results),
                candidates=sum(len(r["candidates"]) for r in results), selected_hits=len(distances),
                exact_frame=sum(r["hit"] and r["selected"] == r["frame"] for r in results),
                paired_contacts=len(paired),
                paired_box_mean_px=round(float(np.mean([r["box_only_error_px"] for r in paired])), 2) if paired else None,
                paired_refined_mean_px=round(float(np.mean([r["distance_px"] for r in paired])), 2) if paired else None,
                any_hits=sum(r["frame"] is not None and any(abs(f-r["frame"]) <= 1 for f in r["candidates"])
                             for r in results),
                mean_error_px=round(float(np.mean(distances)), 2) if distances else None,
                decisions=dict(Counter(r["outcome"] for r in results)),
                predictions=dict(Counter(r["prediction"]["outcome"] for r in estimates)),
                clear_predictions=sum(not r["prediction"]["review_required"] for r in estimates),
                predictions_needing_review=sum(r["prediction"]["review_required"] for r in estimates),
                predictions_with_verdict=len(labeled),
                correct_predictions=sum(r["prediction"]["outcome"] == r["verdict"].replace("-", "_")
                                        for r in labeled),
                conflicting_calls=sum(r["outcome"] != "REVIEW" and r["outcome"].replace("_", "-") !=
                                      r["verdict"].replace("_", "-") for r in results))


def detector_audit(root, detector):
    """One full-frame call per distinct labeled Phoenix frame, no tracking."""
    table = root / "results/evaluation/unseen_detector/detector_frame_audit.csv"
    with table.open(encoding="utf-8-sig", newline="") as stream:
        truth = {(r["video"], int(r["frame"])): [float(r["truth_x"]), float(r["truth_y"])]
                 for r in csv.DictReader(stream) if r["cohort"] == "Phoenix evaluation only"}
    hits = unmatched = 0
    for (name, index), point in sorted(truth.items()):
        cap = cv2.VideoCapture(str(root/"sessions/videos"/name))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Cannot read {name} frame {index}")
            boxes = detector.detect(frame)
            hit = any(np.linalg.norm(d.center-point) <= 15 for d in boxes)
            hits += int(hit)
            unmatched += len(boxes)-int(hit)
        finally:
            cap.release()
    return dict(frames=len(truth), center_hits_15px=hits, unmatched_boxes=unmatched)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--recover", action="store_true")
    parser.add_argument("--fallback", type=Path)
    parser.add_argument("--device", default="0")
    parser.add_argument("--data", type=Path, default=Path("results/transfer_trial_01/data"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    weights = args.weights.resolve()
    detector = tracking_detector(weights, weights.stat().st_mtime_ns, 960, .10, args.device)
    if args.fallback:
        fallback = args.fallback.resolve()
        detector = FullFrameFallback(detector, tracking_detector(fallback, fallback.stat().st_mtime_ns,
                                                                960, .20, args.device))
    recovery = recovery_detector("models/yolo26s.pt", args.device) if args.recover else None
    report = dict(weights=str(args.weights), focused_recovery=args.recover,
                  fallback=str(args.fallback) if args.fallback else None,
                  reserved=score(detector, args.data, "test"), phoenix=detector_audit(args.root, detector))
    print(report, flush=True)
    results = []
    for index, reference in enumerate(reference_windows(args.root)):
        data = track(args.root, reference["video"], reference["start"], reference["end"], detector, recovery)
        (args.output/f"{index:02}.json").write_text(json.dumps(data))
        result = compare_location(data, reference)
        results.append(result)
        print(index, result["video"], result["selected"], result["outcome"], flush=True)
    for group in ("development", "additional"):
        report[group] = summarize([r for r in results if r["group"] == group])
    report["overall"] = summarize(results)
    print(report)
    (args.output/"report.json").write_text(json.dumps(dict(**report, windows=results), indent=2))


if __name__ == "__main__":
    main()
