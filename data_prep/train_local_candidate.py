"""Local transfer experiment on the verified_347 snapshot. Never replace production weights."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil

import yaml


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(root, output, weights):
    snapshot = root / "versions/verified_347_20261215"
    manifest = snapshot / "manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    lineage = json.loads(weights.with_suffix(".training.json").read_text())
    if digest(weights) != lineage["checkpoint_sha256"]:
        raise ValueError("The starting checkpoint does not match its training lineage")
    inventory = json.loads((root / "holdout_manifests/existing_split_manifest.json").read_text())
    sources = {r["path"]: r for r in inventory["recordings"] if r["role"] == "train"}
    # The day recordings share one match. This split measures transfer between
    # recordings and cannot be used as independent venue validation.
    splits = {"turf.mp4": "train", "d1.mp4": "train", "d2.mp4": "train",
              "d3.mp4": "val", "d4.mp4": "test", "d5.mp4": "test"}
    keys = {k: set() for k in splits.values()}
    counts = {k: [0, 0] for k in keys}
    seen = set()
    output.mkdir(parents=True, exist_ok=False)
    data = output / "data"
    for index, row in enumerate(rows):
        source = sources[row["source_video"]]
        if Path(source["path"]).name != row["recording"]:
            raise ValueError("Source name mismatch")
        split = splits[row["recording"]]
        key = source["sha256"]
        if (key in lineage["training_source_keys"]) != (split == "train"):
            raise ValueError("Recording split overlaps starting weights or adds a new training recording")
        keys[split].add(key)
        image, label = [(snapshot / row[k]).resolve() for k in ("image", "label")]
        if not all(p.is_relative_to(snapshot.resolve()) for p in (image, label)):
            raise ValueError("Paths must be inside the dataset")
        negative = int(row["negative"])
        if (row["sha256"] in seen or digest(image) != row["sha256"]
                or row["status"] not in {"verified", "corrected", "accepted", "empty"}
                or negative != int(not label.read_text().strip())):
            raise ValueError(f"Duplicate, changed or invalid sample at row {index}")
        seen.add(row["sha256"])
        counts[split][negative] += 1
        for folder, path in (("images", image), ("labels", label)):
            dest = data / folder / split / f"{index:04d}{path.suffix}"
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(path, dest)
    if len(seen) != 347 or sum(map(len, keys.values())) != len(set.union(*keys.values())):
        raise ValueError("Incomplete snapshot or overlapping recordings")
    config = data / "dataset.yaml"
    config.write_text(yaml.safe_dump({"path": data.as_posix(), "names": {0: "sports ball"},
                                      **{k: f"images/{k}" for k in keys}}))
    info = {"training_source_keys": lineage["training_source_keys"],
            "training_groups": lineage["training_groups"], "starting_checkpoint_sha256": digest(weights),
            "manifest_sha256": digest(manifest), "counts_positive_negative": counts,
            "local_recordings": {k: sorted(v) for k, v in keys.items()},
            "promotion_allowed": False, "limitation": "Day recordings share the same match"}
    (output / "split.json").write_text(json.dumps(info, indent=2))
    return config, info


def augment_cameras(data, seed=17, *, paths=None):
    """Generate one extra view of each verified training frame only.

    Vary zoom, exposure, compression and blur. Keep full labeled boxes in
    the crop and sample the ball position across it, including near edges.
    """
    import cv2
    import numpy as np

    rng = np.random.default_rng(seed)
    images = data / "images/train"
    labels = data / "labels/train"
    paths = sorted(images.glob("*.jpg") if paths is None else paths)
    if any(p.stem.startswith("view_") for p in paths):
        raise ValueError("Use a fresh training split")
    for path in paths:
        image = cv2.imread(str(path))
        h, w = image.shape[:2]
        rows = (labels / f"{path.stem}.txt").read_text().splitlines()
        boxes = np.array([list(map(float, line.split())) for line in rows]).reshape(-1, 5)
        scale = rng.uniform(.42, 1.)
        offsets, sizes = [], []
        for axis, full in enumerate((w, h)):
            center = boxes[:, 1+axis] * full
            radius = boxes[:, 3+axis] * full / 2
            lower = max(0, int(np.floor(np.min(center-radius, initial=full))))
            upper = min(full, int(np.ceil(np.max(center+radius, initial=0))))
            size = min(full, max(round(full*scale), upper-lower))
            offset = int(rng.integers(max(0, upper-size), min(full-size, lower)+1))
            boxes[:, 1+axis] = (center-offset)/size
            boxes[:, 3+axis] *= full/size
            offsets.append(offset)
            sizes.append(size)
        x, y = offsets
        cw, ch = sizes
        view = image[y:y+ch, x:x+cw]
        lut = np.round(255 * (np.arange(256)/255) ** rng.uniform(.65, 1.6)).astype(np.uint8)
        view = cv2.LUT(view, lut)
        if rng.random() < .5:
            length = max(1, round(max(cw, ch)*rng.uniform(.0006, .002)))
            kernel = np.zeros((2*length+1, 2*length+1), np.float32)
            dy = int(rng.integers(-length, length+1))
            cv2.line(kernel, (0, length-dy), (2*length, length+dy), 1)
            view = cv2.filter2D(view, -1, kernel/kernel.sum())
        quality = int(rng.integers(55, 96))
        if not cv2.imwrite(str(images / f"view_{path.name}"), view, [cv2.IMWRITE_JPEG_QUALITY, quality]):
            raise OSError(f"Could not write augmented frame for {path}")
        np.savetxt(labels / f"view_{path.stem}.txt", boxes, fmt=["%d"]+["%.9f"]*4)
    return len(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ball_master", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--camera-views", action="store_true", help="Add simulated camera variations to training")
    args = parser.parse_args()
    os.environ.setdefault("YOLO_OFFLINE", "true")
    import torch
    from ultralytics import YOLO

    weights = Path("results/ball_training/round8_20261215/weights/best.pt")
    output = args.output.resolve()
    config, info = prepare(args.ball_master.resolve(), output, weights)
    if args.camera_views:
        info["extra_training_views"] = augment_cameras(output / "data")
        (output / "split.json").write_text(json.dumps(info, indent=2))
    print(info["counts_positive_negative"], flush=True)
    gpu = torch.cuda.is_available()
    # Keep the pretrained backbone and use modest scale, colour, lighting,
    # rotation and horizontal flip augmentation. Preserve small targets.
    model = YOLO(str(weights))
    model.train(data=str(config), project=str(output), name="run", device=0 if gpu else "cpu",
                epochs=6, batch=4, imgsz=960, workers=0, seed=17, freeze=11,
                amp="bf16" if gpu and torch.cuda.is_bf16_supported() else False,
                optimizer="AdamW", lr0=.00018, lrf=.12, warmup_epochs=.5, warmup_bias_lr=.001,
                mosaic=0, close_mosaic=0, scale=.24, translate=.07, degrees=4,
                fliplr=.5, hsv_h=.035, hsv_s=.4, hsv_v=.4, plots=False, verbose=False)
    best = Path(model.trainer.best)
    info["checkpoint_sha256"] = digest(best)
    best.with_suffix(".training.json").write_text(json.dumps(info, indent=2))
    print(best)


if __name__ == "__main__":
    main()
