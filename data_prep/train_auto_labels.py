"""Fit an isolated YOLO candidate from audited frames and corroborated auto labels.

Auto labels are training hints only. Human frame labels remain the sole source
of negative examples and all checkpoint selection targets. No deployment here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from data_prep.auto_labels import ROUND8, checked_sources, overlap
from data_prep.train_local_candidate import digest, prepare
from umpire.learning import ANNOTATIONS, BASE, atomic, read


def select_boxes(labels, max_frames=40):
    """Balance sources, favoring views near a turn without duplicating neighboring frames."""
    if labels["role"] != "train":
        return []
    turns = [
        t for t in labels["bounces"] if t.get("delivery_candidate", t["label"] == "first_bounce_estimate")
    ]

    def rank(b):
        near = any(t["track"] == b["track"] and abs(t["frame"] - b["frame"]) <= 4 for t in turns)
        return (int(near), b["iou"] + min(b["confidence"], b["second_confidence"]))

    eligible = [
        b
        for b in labels["balls"]
        if b.get("eligible")
        and not b["verified"]
        and min(b["confidence"], b["second_confidence"]) >= 0.25
        and max(b["confidence"], b["second_confidence"]) >= 0.45
        and overlap(b["box"], b["second_box"]) >= 0.50
    ]
    selected = []
    per_track = Counter()
    for b in sorted(eligible, key=rank, reverse=True):
        if per_track[b["track"]] >= 15 or any(abs(b["frame"] - other["frame"]) < 3 for other in selected):
            continue
        selected.append(b)
        per_track[b["track"]] += 1
        if len(selected) >= max_frames:
            break
    return sorted(selected, key=lambda b: b["frame"])


def background_stable(previous, image):
    """Withhold pseudo boxes during pans. A sign moving with the camera is not a ball."""
    if previous is None:
        return False
    h, w = image.shape[:2]
    size = (max(1, round(w * 480 / max(h, w))), max(1, round(h * 480 / max(h, w))))
    a, b = (
        cv2.cvtColor(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        for frame in (previous, image)
    )
    pts = cv2.goodFeaturesToTrack(a, 160, 0.015, 8)
    if pts is None or len(pts) < 12:
        return False
    other, status, error = cv2.calcOpticalFlowPyrLK(a, b, pts, None, winSize=(19, 19), maxLevel=3)
    if other is None:
        return False
    valid = (status.ravel() == 1) & (error.ravel() < 24)
    flow = (other - pts).reshape(-1, 2)[valid]
    if len(flow) < 12:
        return False
    return bool(np.median(np.linalg.norm(flow, axis=1)) < 1.65)


def build(root, master, experiment):
    sources = list(checked_sources(root))
    seed = read(BASE.with_suffix(".training.json"))
    if digest(BASE) != seed["checkpoint_sha256"]:
        raise ValueError("Current teacher does not match lineage")
    config, info = prepare(master, experiment, ROUND8)
    if info["manifest_sha256"] != seed["manifest_sha256"]:
        raise ValueError("Human seed snapshot changed")
    data = experiment / "data"
    split_keys = info["local_recordings"]
    used = set(seed["training_source_keys"])
    groups = set(seed["training_groups"])
    validation = set(split_keys["val"])
    held = set(split_keys["test"])
    for s in read(root / "plan.json"):
        if s["role"] == "test":
            held.update((s["key"], s["group"]))
        elif s["role"] == "val":
            validation.update((s["key"], s["group"]))
    explicit = [
        json.loads(line)
        for line in (ANNOTATIONS / "annotations.jsonl").read_text().splitlines()
        if line.strip()
    ]
    training_labels = []
    validation_labels = []
    checksums = {digest(p) for p in (data / "images").glob("*/*.jpg")}
    for s, path in sources:
        key = s["key"]
        if s["role"] == "val":
            for a in explicit:
                if not a.get("frame_exact") or a["source_key"] != key:
                    continue
                name = f"human_{key[:12]}_{a['frame']}"
                image, label = (ANNOTATIONS / a[field] for field in ("image", "label"))
                if (
                    not all(p.resolve().is_relative_to(ANNOTATIONS.resolve()) for p in [image, label])
                    or digest(image) in checksums
                    or bool(label.read_text().strip()) != (a["kind"] == "ball")
                ):
                    raise ValueError("Invalid or duplicate validation sample")
                checksums.add(digest(image))
                shutil.copyfile(image, data / "images/val" / (name + ".jpg"))
                shutil.copyfile(label, data / "labels/val" / (name + ".txt"))
                validation_labels.append({"frame": a["frame"], "key": key, "kind": a["kind"]})
        if s["role"] != "train" or s.get("exclude_samples"):
            continue
        labels = read(root / "labels" / (key + ".json"))
        if (
            labels["source"] != key
            or labels["role"] != "train"
            or labels["teacher"] != digest(BASE)
            or labels["verifier"] != digest(ROUND8)
        ):
            raise ValueError("Mismatched pseudo-label provenance")
        selected = {b["frame"]: b for b in select_boxes(labels)}
        # Never override an explicit operator label or use rejection as a negative.
        for a in explicit:
            if a["source_key"] == key:
                selected.pop(a["frame"], None)
        feedback = read(Path("results/continuous_learning/feedback.json"), {"sources": []})
        for item in feedback["sources"]:
            if item["key"] == key:
                for clip in item["clips"]:
                    for turn in clip["contacts"]:
                        if turn["rejected"]:
                            for f in range(turn["frame"] - 3, turn["frame"] + 4):
                                selected.pop(f, None)
        if not selected:
            continue
        used.add(key)
        groups.add(s["group"])
        if (used | groups) & (validation | held):
            raise ValueError("Split contamination")
        cap = cv2.VideoCapture(str(path))
        image = None
        try:
            for i in range(max(selected) + 1):
                previous = image
                ok, image = cap.read()
                if not ok:
                    raise ValueError("Incomplete recording")
                if i not in selected or not background_stable(previous, image):
                    continue
                item = selected[i]
                h, w = image.shape[:2]
                x, y, r, t = np.mean([item["box"], item["second_box"]], axis=0)
                if not (0 <= x < r <= w and 0 <= y < t <= h):
                    raise ValueError("Invalid training box")
                name = f"auto_{key[:12]}_{i:06}"
                payload = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 96])[1].tobytes()
                checksum = hashlib.sha256(payload).hexdigest()
                if checksum in checksums:
                    continue
                checksums.add(checksum)
                (data / "images/train" / (name + ".jpg")).write_bytes(payload)
                (data / "labels/train" / (name + ".txt")).write_text(
                    f"0 {(x + r) / (2 * w):.8f} {(y + t) / (2 * h):.8f} {(r - x) / w:.8f} {(t - y) / h:.8f}\n"
                )
                training_labels.append(
                    {
                        "name": name,
                        "key": key,
                        "file": s["file"],
                        "frame": i,
                        "sha256": checksum,
                        "box": [x, y, r, t],
                        "track": item["track"],
                        "agreement": item["iou"],
                        "verified": False,
                    }
                )
        finally:
            cap.release()
    if not training_labels or (used | groups) & (validation | held) or held & validation:
        raise ValueError("No usable pseudo-labels or leakage in split")
    info.update(
        training_source_keys=sorted(used),
        training_groups=sorted(groups),
        validation_keys_and_groups=sorted(validation),
        held_out_keys_and_groups=sorted(held),
        starting_checkpoint_sha256=digest(BASE),
        promotion_allowed=False,
        suggested_training_frames=len(training_labels),
        extra_human_validation=len(validation_labels),
        counts_positive_negative={
            s: [
                sum(bool(f.read_text().strip()) == positive for f in (data / "labels" / s).glob("*.txt"))
                for positive in (True, False)
            ]
            for s in ("train", "val", "test")
        },
        limitation="Automatically corroborated positions are not human truth. Split by recording. Some legacy day sessions overlap.",
    )
    atomic(experiment / "training_samples.json", training_labels)
    atomic(experiment / "validation_samples.json", validation_labels)
    atomic(experiment / "split.json", info)
    return config, info


def verify_prepared(root, experiment):
    """Recheck reservations and selected frames before fitting a prepared dataset."""
    sources = {s["key"]: s for s, _ in checked_sources(root)}
    info = read(experiment / "split.json")
    used = set(info["training_source_keys"]) | set(info["training_groups"])
    protected = set(info["held_out_keys_and_groups"]) | set(info["validation_keys_and_groups"])
    if used & protected:
        raise ValueError("Training now overlaps evaluation")
    records = read(experiment / "training_samples.json")
    train = experiment / "data/images/train"
    val = experiment / "data/images/val"
    expected = {r["name"] for r in records}
    if not expected or expected != {p.stem for p in train.glob("auto_*.jpg")}:
        raise ValueError("Unexpected pseudo-label inventory")
    if list(val.glob("auto_*")):
        raise ValueError("Automatic labels in validation")
    for record in records:
        s = sources.get(record["key"])
        if (
            not s
            or s["role"] != "train"
            or s.get("exclude_samples")
            or s["key"] not in used
            or s["group"] not in used
            or digest(train / (record["name"] + ".jpg")) != record["sha256"]
        ):
            raise ValueError("Training sample or source role changed")


def fit(experiment, epochs, lr, head_only=False):
    os.environ["YOLO_OFFLINE"] = "true"
    import torch
    from ultralytics import YOLO

    info = read(experiment / "split.json")
    if digest(BASE) != info["starting_checkpoint_sha256"] or (experiment / "run").exists():
        raise ValueError("Use a fresh run and unchanged starting weights")
    gpu = torch.cuda.is_available()
    model = YOLO(str(BASE))
    freeze = len(model.model.model) - 1 if head_only else 11
    if head_only:
        # With only a handful of matches, preserve the teacher's running
        # statistics. Only the detection head receives gradient updates.
        def preserve_statistics(trainer):
            for layer in trainer.model.modules():
                if isinstance(layer, torch.nn.BatchNorm2d):
                    layer.eval()

        model.add_callback("on_train_batch_start", preserve_statistics)
    info.update(head_only=head_only, frozen_layers=freeze, learning_rate=lr)
    model.train(
        data=str(experiment / "data/dataset.yaml"),
        project=str(experiment),
        name="run",
        device=0 if gpu else "cpu",
        epochs=epochs,
        patience=6,
        batch=4,
        imgsz=960,
        workers=0,
        seed=31,
        freeze=freeze,
        amp="bf16" if gpu and torch.cuda.is_bf16_supported() else False,
        optimizer="AdamW",
        lr0=lr,
        lrf=0.12,
        warmup_epochs=0.5,
        warmup_bias_lr=lr * 2,
        mosaic=0,
        close_mosaic=0,
        scale=0.24,
        translate=0.07,
        degrees=4,
        fliplr=0.5,
        hsv_h=0.03,
        hsv_s=0.4,
        hsv_v=0.35,
        plots=False,
        verbose=False,
        save_period=1,
    )
    for path in Path(model.trainer.best).parent.glob("*.pt"):
        atomic(path.with_suffix(".training.json"), dict(info, checkpoint_sha256=digest(path)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("master", type=Path)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=0.00008)
    parser.add_argument("--head-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--fit-only", action="store_true")
    args = parser.parse_args()
    output = args.experiment.resolve()
    if not args.fit_only:
        _, manifest = build(args.labels, args.master.resolve(), output)
        print("Counts", manifest["counts_positive_negative"], flush=True)
    if not args.prepare_only:
        verify_prepared(args.labels, output)
        fit(output, args.epochs, args.lr, args.head_only)
