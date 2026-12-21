"""Evaluate measured ball boxes at Studio's operating point on reserved images."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from umpire.ball_appearance import rejection_reason
from umpire.detector import YoloDetector


def score(detector, data, split):
    npos = nneg = captured = spurious = wrong = extra = predictions = 0
    distances = []
    for path in sorted((data / "images" / split).glob("*.jpg")):
        frame = cv2.imread(str(path))
        h, w = frame.shape[:2]
        labels = (data / "labels" / split / path.with_suffix(".txt").name).read_text().splitlines()
        boxes = [box for box in detector.detect(frame) if not rejection_reason(frame, box, "any")]
        predictions += len(boxes)
        if not labels:
            nneg += 1
            spurious += bool(boxes)
            continue
        if len(labels) != 1:
            raise ValueError("Expected one ball per positive frame")
        npos += 1
        _, x, y, bw, bh = map(float, labels[0].split())
        center = np.array([x*w, y*h])
        extent = np.array([bw*w, bh*h]) / 2 + 4
        hits = [np.linalg.norm(box.center-center) for box in boxes
                if np.all(np.abs(box.center-center) <= extent)]
        captured += bool(hits)
        wrong += int(bool(boxes) and not hits)
        extra += int(bool(hits) and len(boxes) > len(hits))
        if hits:
            distances.append(min(hits))
    if not npos or not nneg:
        raise ValueError("Need labeled ball and empty frames")
    return dict(positive=npos, negative=nneg, detected=captured,
                predictions=predictions, precision=round(captured/predictions, 4) if predictions else None,
                recall=round(captured/npos, 4),
                wrong_only=wrong, extra_wrong=extra, false_on_empty=spurious,
                median_center_error_px=round(float(np.median(distances)), 2) if distances else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    root = args.experiment
    models = {"coco": Path("models/yolo26s.pt"),
              "round8": Path("results/ball_training/round8_20261215/weights/best.pt"),
              "transfer": root / "run/weights/best.pt"}
    report = {}
    for name, path in models.items():
        detector = YoloDetector(str(path), 960, .10, args.device)
        detector.enable_replay()
        report[name] = {split: score(detector, root / "data", split) for split in ("val", "test")}
        print(name, report[name], flush=True)
    (root / "comparison.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
