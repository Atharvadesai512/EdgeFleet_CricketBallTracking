"""Fit a small second-stage model on the existing verified training split.

All negatives are predictions away from the verified target or on labeled
empty frames. Do not use predictions from unreviewed uploads as ground truth.
"""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from umpire.annotation_store import source_key
from umpire.learning import BASE, atomic, read
from umpire.temporal_detector import features


def recordings(root, manifest, lineage):
    allowed = set(lineage["local_recordings"]["train"])
    protected = set(lineage["local_recordings"]["val"] + lineage["local_recordings"]["test"])
    if not allowed or allowed & protected or not allowed.issubset(lineage["training_source_keys"]):
        raise ValueError("Overlapping or unverified recording roles")
    if source_key(manifest) != lineage["manifest_sha256"]:
        raise ValueError("Manifest changed since the seed split")
    groups = defaultdict(list)
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            video = (root/row["source_video"]).resolve()
            if not video.is_relative_to(root.resolve()):
                raise ValueError("Video outside dataset")
            if row["split"] == "train" and source_key(video) in allowed:
                groups[video].append(row)
    if {source_key(p) for p in groups} != allowed:
        raise ValueError("Incomplete training split")
    return groups


def collect(video, rows, snapshot, detector):
    wanted = {int(row["frame"]): row for row in rows}
    samples = []
    cap = cv2.VideoCapture(str(video))
    previous = older = None
    try:
        for i in range(max(wanted)+1):
            if not cap.grab():
                raise ValueError("Incomplete training recording")
            if not any(i+j in wanted for j in range(3)):
                continue
            ok, image = cap.retrieve()
            if not ok:
                raise ValueError("Could not decode a training exposure")
            if i in wanted and i >= 2:
                row = wanted[i]
                source, label = [(snapshot/row[k]).resolve() for k in ("image", "label")]
                if (not all(p.is_relative_to(snapshot.resolve()) for p in (source, label))
                        or source_key(source) != row["sha256"]):
                    raise ValueError("Changed training sample")
                reference = cv2.imread(str(source))
                if reference.shape != image.shape or cv2.mean(cv2.absdiff(image, reference))[0] > 8:
                    raise ValueError(f"Training exposure mismatch for {video.name} at {i}")
                target = label.read_text().split()
                if bool(target) == bool(int(row["negative"])):
                    raise ValueError("Training label mismatch")
                if target:
                    _, x, y, w, h = map(float, target)
                    height, width = image.shape[:2]
                    center = np.array([x*width, y*height])
                    radius = np.array([w*width, h*height])/2
                for size in (960, 640):
                    for box in detector.detect(image, imgsz=size)[:16]:
                        values = features(image, previous, older, box)
                        if values is None:
                            continue
                        hit = False
                        if target:
                            error = abs(box.center-center)
                            hit = np.all(error <= radius+2)
                            if not hit and np.all(error <= 2*radius+4):
                                continue
                        samples.append((values, int(hit)))
            older, previous = previous, image
    finally:
        cap.release()
    return samples


def fit(samples):
    x = np.asarray([v for v, _ in samples], dtype=float)
    y = np.asarray([label for _, label in samples], dtype=float)
    if len(y) < 2 or not 0 < y.sum() < len(y) or not np.isfinite(x).all():
        raise ValueError("Need both positive and negative examples")
    # L2-regularized logistic regression. Fold normalization into the
    # intercept and slopes so inference requires only a short dot product.
    center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .03)
    z = np.column_stack([np.ones(len(y)), (x-center)/scale])
    beta = np.zeros(z.shape[1])
    penalty = np.eye(len(beta))*5
    penalty[0, 0] = 0
    # A frame often contributes many background proposals and just one
    # ball. Balance the two classes before fitting the motion scorer.
    weights = np.where(y > 0, .5/y.mean(), .5/(1-y.mean()))
    for _ in range(30):
        p = 1/(1+np.exp(np.clip(-z@beta, -40, 40)))
        hessian = z.T @ ((weights*p*(1-p))[:, None]*z)+penalty
        step = np.linalg.solve(hessian, z.T@(weights*(p-y))+penalty@beta)
        beta -= step
        if np.linalg.norm(step) < 1e-7:
            break
    coef = beta[1:]/scale
    return dict(version=2, intercept=float(beta[0]-center@coef), coefficients=coef.tolist(),
                positives=int(y.sum()), negatives=int(len(y)-y.sum()))


def main():
    from umpire.ball_tracking import tracking_detector
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    snapshot = args.root/"datasets/ball_master/versions/verified_347_20261215"
    seed = read(BASE.with_suffix(".training.json"))
    if source_key(BASE) != seed["checkpoint_sha256"]:
        raise ValueError("Seed checkpoint mismatch")
    groups = recordings(args.root, snapshot/"manifest.csv", seed)
    detector = tracking_detector(BASE.resolve(), BASE.stat().st_mtime_ns, 960, .006, args.device)
    training = []
    for path, rows in groups.items():
        samples = collect(path, rows, snapshot, detector)
        print(path.name, len(samples), sum(y for _, y in samples), flush=True)
        training.extend(samples)
    model = fit(training)
    model.update(training_sources=sorted(source_key(path) for path in groups),
                 checkpoint=seed["checkpoint_sha256"], manifest=seed["manifest_sha256"])
    atomic(args.output, model)


if __name__ == "__main__":
    main()
