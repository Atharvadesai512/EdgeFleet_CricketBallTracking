"""Score the recorded primary track on manually annotated validation frames."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from data_prep.auto_labels import checked_sources, detector, overlap, scan
from data_prep.score_auto_candidate import labeled, metrics
from umpire.annotation_store import source_key
from umpire.ball_tracking import recovery_detector
from umpire.detector import FullFrameFallback
from umpire.learning import BASE, EXTRA, RECOVERY, atomic, read
from umpire.tracklet_linking import path_id, primary_path


def match_frame(row, truth):
    identity = primary_path(row)
    boxes = [o["box"] for o in row["observations"] if identity is not None and path_id(o) == identity]
    errors = []
    iou = 0.0
    if truth is not None:
        center = (truth[:2] + truth[2:]) / 2
        for box in boxes:
            point = (np.array(box[:2]) + box[2:]) / 2
            if np.all(abs(point - center) <= (truth[2:] - truth[:2]) / 2 + 4):
                errors.append(float(np.linalg.norm(point - center)))
            iou = max(iou, overlap(box, truth))
    return {
        "frame": row["frame"],
        "positive": truth is not None,
        "hit": bool(errors),
        "predictions": len(boxes),
        "error_px": min(errors, default=None),
        "iou": iou,
    }


def compare(root, experiments):
    first = experiments[0]
    records = read(first / "validation_samples.json")
    truth = {name: box for name, _, box in labeled(first / "data", "val") if name.startswith("human_")}
    by_source = defaultdict(dict)
    for r in records:
        key, f = r["key"], r["frame"]
        by_source[key][f] = truth[f"human_{key[:12]}_{f}"]
    sources = {s["key"]: (s, path) for s, path in checked_sources(root) if s["role"] == "val"}
    if not by_source or not by_source.keys() <= sources.keys():
        raise ValueError("Missing manual validation sources")
    targets = {"baseline": BASE}
    for trial in experiments:
        path = trial / "selected.pt"
        info = read(path.with_suffix(".training.json"))
        if (
            read(trial / "validation_samples.json") != records
            or source_key(path) != info["checkpoint_sha256"]
            or source_key(BASE) != info["starting_checkpoint_sha256"]
            or (
                set(info["training_groups"] + info["training_source_keys"])
                & (set(by_source) | {sources[k][0]["group"] for k in by_source})
            )
        ):
            raise ValueError("Different validation, overlapping training or changed weights")
        targets[trial.name] = path
    recovery = recovery_detector(RECOVERY, "0")
    extra = detector(EXTRA, 0.20)
    report = {}
    for name, weights in targets.items():
        primary = detector(weights)
        if name != "baseline":
            motion = read(weights.with_suffix(".temporal.json"))
            if motion["checkpoint"] != source_key(weights):
                raise ValueError("Mismatched temporal scorer")
            primary.temporal_model = motion
        model = FullFrameFallback(primary, extra)
        results = []
        for key, frames in by_source.items():
            s, path = sources[key]
            rows, _, _, _ = scan(path, s.get("calibration"), model, recovery)
            results.extend(dict(match_frame(rows[f], box), video=s["file"]) for f, box in frames.items())
        report[name] = {"overall": metrics(results), "frames": results}
        print(name, report[name]["overall"], flush=True)
    atomic(root / "recorded_tracks.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("labels", type=Path)
    p.add_argument("experiments", type=Path, nargs="+")
    args = p.parse_args()
    compare(args.labels, args.experiments)
