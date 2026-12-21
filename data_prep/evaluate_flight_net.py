"""Compare independent and fallback detections on verified out-of-training frames."""

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from umpire.annotation_store import source_key
from umpire.ball_appearance import rejection_reason
from umpire.ball_search import AdaptiveBallSearch
from umpire.flight_net import FlightDetector
from umpire.learning import BASE, EXTRA, read

from .learning_validation import detector_for
from .train_flight_net import frames


def evaluate(root, weights, split, thresholds, long_side=1536):
    snapshot = root / "datasets/ball_master/versions/verified_347_20261215"
    manifest = snapshot / "manifest.csv"
    lineage = read(BASE.with_suffix(".training.json"))
    specialist = read(EXTRA.with_suffix(".training.json"))
    model = read(weights.with_suffix(".json"))
    allowed = set(lineage["local_recordings"][split])
    if (
        split not in ("val", "test")
        or not allowed
        or allowed.intersection(
            model["training_sources"]
            + lineage["training_source_keys"]
            + specialist["training_source_keys"]
        )
        or source_key(weights) != model["sha256"]
        or source_key(manifest) != model["manifest"]
        or model["manifest"] != lineage["manifest_sha256"]
    ):
        raise ValueError("Invalid split or model provenance")
    groups = defaultdict(list)
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            path = (root / row["source_video"]).resolve()
            if path.is_relative_to(root.resolve()) and source_key(path) in allowed:
                groups[path].append(row)
    if {source_key(path) for path in groups} != allowed:
        raise ValueError("Missing recordings")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    net = FlightDetector(weights, device, long_side)
    baseline = detector_for(
        BASE.resolve(), 0 if device.startswith("cuda") else "cpu", False
    )
    stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "empty_fp": 0})
    search = AdaptiveBallSearch(baseline, "any")
    times = []
    fallback_times = []
    for video, rows in groups.items():
        for index, stack, box, image in frames(
            video, rows, snapshot, include_current=True
        ):
            if not times:
                net.detect(
                    np.zeros((160, 160, 3), np.uint8),
                    scale=min(1.0, long_side / max(image.shape)),
                )
                baseline.detect(image[:272, :272], imgsz=416)
            raw, proposals = baseline.detect_with_proposals(image)
            yolo = [b for b in raw if not rejection_reason(image, b, "any")]
            tic = time.perf_counter()
            motion = (
                []
                if stack is None
                else [
                    b
                    for b in net.detect(stack, min(thresholds))
                    if not rejection_reason(image, b, "any")
                ]
            )
            times.append(1000 * (time.perf_counter() - tic))
            tic = time.perf_counter()
            extra = (
                None
                if yolo or stack is None
                else net.recover(
                    (stack[:, :, 0], stack[:, :, 1], image), proposals, search
                )
            )
            fallback_times.append(1000 * (time.perf_counter() - tic))
            candidates = {
                "baseline": yolo,
                "confirmed": yolo or ([extra] if extra else []),
            }
            for t in thresholds:
                boxes = [b for b in motion if b.conf >= t][:1]
                candidates[f"net_{t}"] = boxes
                candidates[f"fallback_{t}"] = yolo or boxes
            for name, pred in candidates.items():
                tp = int(
                    box is not None
                    and any(
                        np.all(abs(b.center - box[:2]) <= box[2:] / 2 + 4) for b in pred
                    )
                )
                result = stats[name]
                result["tp"] += tp
                result["fp"] += len(pred) - tp
                result["fn"] += int(box is not None) - tp
                result["empty_fp"] += int(box is None and bool(pred))
    for s in stats.values():
        s.update(
            precision=round(s["tp"] / max(1, s["tp"] + s["fp"]), 3),
            recall=round(s["tp"] / max(1, s["tp"] + s["fn"]), 3),
        )
    return {
        "split": split,
        "frames": len(times),
        "long_side": long_side,
        "sources": sorted(allowed),
        "candidate": model["sha256"],
        "median_ms": float(np.median(times[1:])),
        "metrics": dict(stats),
        "search": dict(search.stats),
        "recovery_mean_ms": float(np.mean(fallback_times)),
        "recovery_p95_ms": float(np.percentile(fallback_times, 95)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("split", choices=["val", "test"])
    parser.add_argument("threshold", nargs="+", type=float)
    args = parser.parse_args()
    results = evaluate(args.root, args.weights, args.split, args.threshold)
    args.weights.with_suffix("." + args.split + ".json").write_text(
        json.dumps(results, indent=2)
    )
    print(json.dumps(results))
