"""Fit a review-only contact classifier from verified first-bounce timings.

Use the manual contact CSV, development traces and a reviewed Studio snapshot.
No YOLO labels are created. Only sources in both training plans are eligible.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from umpire.annotation_store import source_key
from umpire.contact_sequence import N_FEATURES, VERSION, features, score
from umpire.learning import ANNOTATIONS, BASE, RUNS, atomic, read
from umpire.tracklet_linking import path_id


def labeled_windows(rows, frame, point):
    # The human contact identifies which path to score. Non-contact samples
    # come only from nearby timings on that same path, never other plays.
    candidates = []
    for row in rows:
        if row["frame"] != frame:
            continue
        for o in row["observations"]:
            l, t, r, b = o["box"]
            distance = np.hypot((l + r) / 2 - point[0], b - point[1])
            if distance <= max(5, r - l, b - t):
                candidates.append((distance, path_id(o)))
    if not candidates:
        return []
    identity = min(candidates)[1]
    points = [
        (r["frame"], o)
        for r in rows
        for o in r["observations"]
        if abs(r["frame"] - frame) <= 14
        and path_id(o) == identity
        and o.get("search") != "temporal_yolo"
        and o["confidence"] >= 0.1
    ]
    windows = []
    for i in range(3, len(points) - 2):
        delta = abs(points[i][0] - frame)
        if delta == 1 or delta > 8:
            continue
        vector = features(points[i - 3 : i + 3])
        if vector:
            windows.append((vector, int(delta == 0)))
    if len(windows) < 2 or sum(y for _, y in windows) != 1:
        return []
    return windows


def collect(root, traces, feedback, plan):
    evaluation = root / "results/evaluation"
    sources = read(evaluation / "temporal_video_dataset/review_queue.json")["recordings"]
    seed = read(BASE.with_suffix(".training.json"))["local_recordings"]
    protected = set(seed["val"] + seed["test"])
    locked = read(ANNOTATIONS / "split_plan.json", {}).get("sources", {})
    protected.update(k for k, v in locked.items() if v["role"] != "train")
    reserved_groups = {v["group"] for v in locked.values() if v["role"] != "train"}
    verified = evaluation / "model_training_evidence/manual_verification/verified_contact_references.csv"
    with verified.open(encoding="utf-8-sig", newline="") as f:
        truth = {
            (r["video"], int(r["first_bounce_frame"])): json.loads(r["first_bounce_xy"])
            for r in csv.DictReader(f)
        }
    samples = {}
    for i, ref in enumerate(read(traces / "regression.json")["windows"]):
        entry = sources.get(ref["video"], {})
        key = entry.get("sha256")
        f = ref["frame"]
        point = truth.get((ref["video"], f))
        if (
            not point
            or entry.get("split") != "train"
            or key not in seed["train"]
            or key in protected
            or entry["session"] in reserved_groups
            or ref["end"] > entry["allowed_end_exclusive"]
        ):
            continue
        data = read(traces / f"ref_{i}.json")
        if (
            source_key(root / data["calibration"]["video"]) != key
            or data["rows"][0]["frame"] != ref["start"]
            or data["rows"][-1]["frame"] + 1 != ref["end"]
        ):
            raise ValueError("Mismatched development trace")
        samples[key, f] = labeled_windows(data["rows"], f, point)

    approved = {r["key"] for r in read(plan) if r["role"] == "train" and not r.get("exclude_samples")}
    snapshot = read(feedback)
    if snapshot["issues"]:
        raise ValueError("Resolve inconsistent review sources first")
    for s in snapshot["sources"]:
        key = s["key"]
        if key not in approved or key in protected or s["role"] != "train" or s["group"] in reserved_groups:
            continue
        for clip in s["clips"]:
            job = read(RUNS / (clip["job"] + ".json"))
            if job.get("source_sha256") != key:
                continue
            for label in clip["contacts"]:
                if label["rejected"]:
                    continue
                f = label["frame"]
                path = RUNS / ("ball_track_" + clip["job"] + ".tracks.jsonl")
                with path.open(encoding="utf-8") as stream:
                    data = [json.loads(line) for line in stream]
                samples[key, f] = labeled_windows(data, f, label["point"])
    return {k: v for k, v in samples.items() if v}


def fit(samples):
    # Balance the two classes within each delivery, then give every delivery equal weight.
    examples = [(v, y, 1 if y else 1 / (len(group) - 1)) for group in samples.values() for v, y in group]
    x, y, w = map(np.asarray, zip(*examples))
    w /= w.sum()
    weights = np.zeros(N_FEATURES)
    for _ in range(500):
        predictions = 1 / (1 + np.exp(-np.clip(x @ weights, -40, 40)))
        grad = x.T @ (w * (predictions - y))
        grad[1:] += 0.035 * weights[1:]
        weights -= 0.2 * grad
    return weights.round(8).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "traces", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--feedback", type=Path, default=Path("results/continuous_learning/feedback.json"))
    parser.add_argument("--plan", type=Path, default=Path("results/auto_labels_01/plan.json"))
    args = parser.parse_args()
    samples = collect(args.root, args.traces, args.feedback, args.plan)
    keys = sorted({k for k, _ in samples})
    if len(keys) < 2:
        raise ValueError("Need verified contacts on at least two separate training recordings")
    wins = 0
    for key in keys:
        weights = fit({k: v for k, v in samples.items() if k[0] != key})
        for (source, _), windows in samples.items():
            if source == key:
                wins += int(
                    max(score(x, weights) for x, y in windows if y)
                    > max(score(x, weights) for x, y in windows if not y)
                )
    model = {
        "schema": VERSION,
        "weights": fit(samples),
        "review_only": True,
        "training_keys": keys,
        "contacts": len(samples),
        "nearby_negatives": sum(len(v) - 1 for v in samples.values()),
        "leave_recording_out_top_rank": wins,
    }
    atomic(args.output, model)
    print(json.dumps(model, indent=2))


if __name__ == "__main__":
    main()
