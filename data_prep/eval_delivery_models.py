"""Compare frozen ball checkpoints on existing labelled review windows."""

from __future__ import annotations

import csv
from collections import Counter
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from batch02_common import MODEL_V2, ROOT, VIDEO_DIR

sys.path.insert(0, str(ROOT))
from umpire.activity import scan_windows
from umpire.detector import Detectors
from umpire.midline import MiddleLineCalibration
from umpire.pipeline import UmpirePipeline
from umpire.settings import UmpireSettings

EVAL = ROOT / "results" / "evaluation"
RUN = ROOT / "results" / "ball_training" / "ball_v4_real_data"


def cases():
    gate = EVAL / "release_gate"
    for row in json.loads((gate / "validation.json").read_text())["independent"]:
        saved = json.loads((gate / row["raw_result"]).read_text())
        yield ("sample regression", ROOT / saved["video"], saved["start_frame"], saved["end_frame"],
               row["reference_frame"], row["reference_point"], row["reference_side"], saved["calibration"])
    review_runs = sorted((ROOT / "sessions").glob("turf_analysis_*/review_*.json"))
    calibrations = {}
    sources = {(VIDEO_DIR / name).relative_to(ROOT).as_posix() for name in ("turf3.mp4", "turf4.mp4")}
    for review in review_runs:
        data = json.loads(review.read_text())
        path = review.parent / "calibration.json"
        if data.get("video_id") in sources and path.exists():
            cal = json.loads(path.read_text())
            if cal.get("verified") and cal.get("pitch") and cal.get("release_point") and cal.get("batsman_point"):
                calibrations[Path(data["video_id"]).name] = cal
    for row in json.loads((EVAL / "underarm_first_bounce.json").read_text())["deliveries"]:
        name = row["video"]
        if name in calibrations and row["reference_frame"] is not None:
            yield (name, VIDEO_DIR / name, row["start"], row["end_exclusive"],
                   row["reference_frame"], row["reference_point_px"], row["reference_verdict"],
                   calibrations[name])


def read_frame(cap, index):
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    if not ok:
        raise ValueError(f"Cannot decode source frame {index}")
    return frame


def audit_centers(detector, model):
    rows = []
    references = json.loads((EVAL / "underarm_first_bounce.json").read_text())["deliveries"]
    for case in references:
        annotations = case.get("detection_tracking_audit") or []
        if not annotations:
            continue
        cap = cv2.VideoCapture(str(VIDEO_DIR / case["video"]))
        try:
            for annotation in annotations:
                frame = annotation["frame"]
                truth = np.asarray(annotation["manual_center"])
                boxes = detector.ball_detections(read_frame(cap, frame))
                nearest = min(boxes, key=lambda box: np.linalg.norm(box.center - truth), default=None)
                error = float(np.linalg.norm(nearest.center - truth)) if nearest is not None else None
                matching = error is not None and error <= 22
                rows.append(dict(model=model, video=case["video"], frame=frame,
                                 truth_x=int(truth[0]), truth_y=int(truth[1]),
                                 boxes=len(boxes), matched=matching, unmatched=len(boxes) - int(matching),
                                 error_px=round(error, 2) if error is not None else None,
                                 confidence=round(nearest.conf, 3) if nearest is not None else None))
        finally:
            cap.release()
    return rows


def replay(detectors, settings, case, folder, model, detector_first=False):
    group, video, start, end, truth_frame, truth_point, truth_side, raw_cal = case
    cal = MiddleLineCalibration.from_dict(raw_cal)
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps:
            raise ValueError(f"Cannot read {video}")
        ref = read_frame(cap, cal.reference_frame)
        before = time.perf_counter()
        calls, boxes_returned = detectors.ball.calls, detectors.ball.boxes_returned
        windows, scanned = scan_windows(video, cal, start, end, fps)
        if detector_first:
            windows = ((start, end),)
        pipe = UmpirePipeline(cal, settings, fps, detectors=detectors, reference_image=ref, log=lambda _: None,
                              detector_first=detector_first)
        frames = 0
        for lo, hi in windows:
            pipe.begin_window()
            cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
            for index in range(lo, hi):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Cannot decode {video.name} frame {index}")
                pipe.process(frame, index, cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
                frames += 1
            pipe.finalize()
        seconds = time.perf_counter() - before
        detector_calls = detectors.ball.calls - calls
        proposals = detectors.ball.boxes_returned - boxes_returned
        decision = max(pipe.decisions, key=lambda d: d["frame_start"], default={})
        fit = decision.get("bounce_frame")
        point = decision.get("bounce_point")
        candidate = decision.get("candidate") or {}
        verdict = decision.get("outcome", "REVIEW")
        reason = decision.get("reason", "No verified delivery")
        images = pipe.decision_images.get(decision.get("delivery"), {})
        tag = f"{video.stem}_{truth_frame}_{model}"
        for kind, data in images.items():
            (folder / f"{tag}_{kind}.jpg").write_bytes(data)
        tiles = []
        for index in sorted({truth_frame - 2, truth_frame, truth_frame + 2, candidate.get("frame", truth_frame)}):
            original = read_frame(cap, index)
            annotated = original.copy()
            boxes = detectors.ball_detections(original)
            cv2.line(annotated, tuple(map(round, cal.p1)), tuple(map(round, cal.p2)), (255, 220, 0), 3)
            trajectory = np.asarray([s["center"] for s in decision.get("trajectory", [])], dtype=np.int32)
            if len(trajectory) >= 2:
                cv2.polylines(annotated, [trajectory], False, (255, 150, 35), 3)
            for box in boxes:
                x1, y1, x2, y2 = map(round, box.box)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 230), 3)
                cv2.putText(annotated, f"{box.conf:.2f}", (x1, max(20, y1 - 7)), 0, .7, (0, 255, 230), 2)
            if index == truth_frame and truth_point is not None:
                cv2.circle(annotated, tuple(map(round, truth_point)), 9, (0, 255, 0), 3)
            if index == fit and point is not None:
                cv2.circle(annotated, tuple(map(round, point)), 10, (220, 0, 255), 3)
            pair = np.hstack((cv2.resize(original, (560, 315)), cv2.resize(annotated, (560, 315))))
            tile = cv2.copyMakeBorder(pair, 0, 66, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
            cv2.putText(tile, f"{video.name} | {index} | {index / fps:.3f} s | truth {truth_side} | {model} {verdict}"
                        f" | YOLO boxes {len(boxes)}", (8, 336), 0, .58, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(tile, f"Side {decision.get('side', 'unknown')} | fit {fit} {point} | "
                        f"uncertainty {decision.get('uncertainty_px')} px | {reason}"[:135],
                        (8, 362), 0, .49, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
        cv2.imwrite(str(folder / f"{tag}.jpg"), np.vstack(tiles))
        return dict(group=group, video=video.name, truth_frame=truth_frame, truth_side=truth_side,
                    model=model, delivered=len(pipe.decisions), verdict=verdict, reason=reason,
                    candidate_frame=candidate.get("frame"), fitted_frame=fit,
                    error_frames=fit-truth_frame if fit is not None else None,
                    error_px=round(float(np.linalg.norm(np.asarray(point) - truth_point)), 2)
                    if point is not None and truth_point is not None else None,
                    scanned_frames=scanned, analysed_frames=frames, seconds=round(seconds, 3),
                    detector_calls=detector_calls, probe_frames=pipe.detector_probe_frames, proposals=proposals)
    finally:
        cap.release()


def main():
    candidate = RUN / "weights" / "best.pt"
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    folder = RUN / "detector_first_evidence"
    folder.mkdir(exist_ok=True)
    settings = UmpireSettings.load()
    selected = list(cases())
    rows = []
    centers = []
    variants = (("v2", MODEL_V2, False), ("v4", candidate, False),
                ("v2_detector_first", MODEL_V2, True), ("v4_detector_first", candidate, True))
    for name, weights, detector_first in variants:
        detector = Detectors(str(weights), "", settings.ball_imgsz, settings.ball_conf, with_person=False)
        if not detector_first:
            centers.extend(audit_centers(detector, name))
        for case in selected:
            row = replay(detector, settings, case, folder, name, detector_first)
            rows.append(row)
            print(row, flush=True)
    with (RUN / "detector_first_comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    if centers:
        with (RUN / "detector_first_center_audit.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=centers[0])
            writer.writeheader()
            writer.writerows(centers)
    summary = {}
    for name, _, _ in variants:
        for group in sorted({row["group"] for row in rows}):
            selection = [row for row in rows if row["model"] == name and row["group"] == group]
            paired = [(str(row["truth_side"]).replace("-", "_"), row["verdict"]) for row in selection]
            truth = [(actual, predicted) for actual, predicted in paired if actual in {"LEGAL", "NO_BALL"}]
            fitted = [row for row in selection if row["fitted_frame"] is not None]
            summary[f"{name} {group}"] = {
                "cases": len(selection),
                "binary_truth": len(truth),
                "correct_binary": sum(actual == predicted for actual, predicted in truth),
                "review": sum(predicted == "REVIEW" for _, predicted in paired),
                "detector_calls": sum(row["detector_calls"] for row in selection),
                "probe_frames": sum(row["probe_frames"] for row in selection),
                "false_legal": sum(actual == "NO_BALL" and predicted == "LEGAL" for actual, predicted in truth),
                "false_no_ball": sum(actual == "LEGAL" and predicted == "NO_BALL" for actual, predicted in truth),
                "missed_no_ball": sum(actual == "NO_BALL" and predicted != "NO_BALL" for actual, predicted in truth),
                "confusion": dict(Counter(f"{actual} -> {predicted}" for actual, predicted in paired)),
                "fits_within_one_frame": sum(abs(row["error_frames"]) <= 1 for row in fitted),
                "mean_fit_error_px": round(float(np.mean([row["error_px"] for row in fitted])), 2) if fitted else None,
                "processed_fps": round(sum(row["analysed_frames"] for row in selection)
                                       / sum(row["seconds"] for row in selection), 2),
            }
    (RUN / "detector_first_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
