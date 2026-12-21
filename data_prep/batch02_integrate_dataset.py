"""Copy verified new frames into a new YOLO dataset.

The original new_dataset/yolo_ball_dataset is only read. Existing train,
validation, and test images stay in their splits. New frames are added by
delivery: one delivery never crosses a split, deliveries are grouped per
video, and none of them enter test. Reserved and test videos are refused.

A separate new_val folder holds the held-out new deliveries when a video
contributes at least five verified deliveries.

    python data_prep/batch02_integrate_dataset.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
from pathlib import Path

from batch02_common import (
    EXPECTED_COUNTS,
    GUARDED_KEYS,
    ORIGINAL_DATASET,
    V4_DATASET,
    assert_no_test_contamination,
    count_images,
    integrated_stem,
    list_all_extracted_frames,
    parse_yolo_line,
    read_all_status,
    read_yolo_boxes,
    spec,
    training_keys,
)


def _file_hash(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _original_split(split: str) -> list[Path]:
    images = count_images(ORIGINAL_DATASET / "images" / split)
    if len(images) != EXPECTED_COUNTS[split]:
        raise RuntimeError(
            f"Original {split} set has {len(images)} images, "
            f"expected {EXPECTED_COUNTS[split]}. Refusing to build a new dataset."
        )
    return images


def _delivery_groups(frames, status, verified_only=False) -> dict[tuple[str, int], list[dict]]:
    groups: dict[tuple[str, int], list[dict]] = {}
    pending = []
    for frame in frames:
        key = (frame["video"], frame["delivery_id"], frame["frame"])
        state = status.get(key, "pending")
        if state == "pending":
            pending.append(frame["image"].name)
            continue
        if state == "rejected":
            continue
        if state not in {"accepted", "corrected", "empty"}:
            raise RuntimeError(f"Unknown status {state} for {frame['image'].name}")
        _require_verified(frame, state)
        groups.setdefault((frame["video"], frame["delivery_id"]), []).append(frame)
    if pending and not verified_only:
        preview = ", ".join(pending[:8])
        raise RuntimeError(
            f"{len(pending)} frames are still unverified ({preview}). "
            "Finish batch02_review_labels.py for every training video."
        )
    if not groups:
        raise RuntimeError("No verified frames to add.")
    if pending:
        print(f"Excluded {len(pending)} pending frames from this training dataset.")
    return groups


def _require_verified(frame: dict, state: str) -> None:
    path = frame["verified"]
    if not path.is_file():
        raise RuntimeError(f"Missing verified label for {frame['image'].name}")
    boxes = read_yolo_boxes(path)
    if state == "empty":
        if boxes:
            raise RuntimeError(f"{frame['image'].name} is marked empty but has a box")
        return
    if len(boxes) != 1:
        raise RuntimeError(f"{frame['image'].name} must have exactly one verified box")
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            parse_yolo_line(line, path)


def _holdout_ids(delivery_ids: list[int]) -> list[int]:
    """Hold out the last deliveries of one video when there are enough."""
    count = len(delivery_ids)
    if count < 5:
        return []
    holdout = min(max(1, round(count * 0.2)), count - 3)
    return delivery_ids[-holdout:]


def _copy_pair(image: Path, label: Path, split: str, new_name: str | None = None) -> None:
    image_name = new_name or image.name
    label_name = f"{Path(image_name).stem}.txt"
    image_out = V4_DATASET / "images" / split / image_name
    label_out = V4_DATASET / "labels" / split / label_name
    image_out.parent.mkdir(parents=True, exist_ok=True)
    label_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image, image_out)
    shutil.copy2(label, label_out)


def _original_label(image: Path, split: str) -> Path:
    label = ORIGINAL_DATASET / "labels" / split / f"{image.stem}.txt"
    if not label.is_file():
        raise FileNotFoundError(label)
    return label


def _write_yaml(name: str, val_split: str) -> None:
    content = (
        f"path: {V4_DATASET.resolve().as_posix()}\n"
        "train: images/train\n"
        f"val: images/{val_split}\n"
        "test: images/test\n"
        "\n"
        "nc: 1\n"
        "names:\n"
        "  0: cricket_ball\n"
    )
    assert_no_test_contamination(content, name)
    (V4_DATASET / name).write_text(content, encoding="utf-8")


def _check_integrity() -> None:
    splits = {}
    hashes = {}
    for split in ("train", "val", "test", "new_val"):
        images = count_images(V4_DATASET / "images" / split)
        labels = list((V4_DATASET / "labels" / split).glob("*.txt"))
        image_stems = {path.stem for path in images}
        label_stems = {path.stem for path in labels}
        if image_stems != label_stems:
            missing = sorted(image_stems.symmetric_difference(label_stems))[:10]
            raise RuntimeError(f"Label mismatch in {split}: {missing}")
        for label in labels:
            text = label.read_text(encoding="utf-8").strip()
            if not text:
                continue
            for line in text.splitlines():
                if line.strip():
                    parse_yolo_line(line, label)
        for image in images:
            digest = _file_hash(image)
            if digest in hashes:
                prev_split, prev_name = hashes[digest]
                same_holdout_copy = (
                    prev_name == image.name and {prev_split, split} == {"val", "new_val"}
                )
                if not same_holdout_copy:
                    raise RuntimeError(f"Duplicate image bytes: {image.name} and {prev_name}")
            hashes[digest] = (split, image.name)
        splits[split] = image_stems

    if splits["test"] & splits["train"] or splits["test"] & splits["val"]:
        raise RuntimeError("Test images also appear in train or val")
    if splits["new_val"] & splits["train"] or splits["new_val"] & splits["test"]:
        raise RuntimeError("A new validation frame is also in train or test")
    if not splits["new_val"] <= splits["val"]:
        raise RuntimeError("new_val contains a frame that is not in val")
    overlap = splits["train"] & splits["val"]
    if overlap:
        raise RuntimeError(f"Train/val filename overlap: {sorted(overlap)[:5]}")

    original_test = {path.stem for path in _original_split("test")}
    original_val = {path.stem for path in _original_split("val")}
    original_train = {path.stem for path in _original_split("train")}
    if splits["test"] != original_test:
        raise RuntimeError("Test split changed. It must stay the original 58 images.")
    if not original_val <= splits["val"]:
        raise RuntimeError("Some original validation images are missing from val")
    if not original_train <= splits["train"]:
        raise RuntimeError("Some original training images are missing from train")

    for key in GUARDED_KEYS:
        forbidden = f"{spec(key).key}_delivery"
        for split in ("train", "val", "new_val"):
            leaked = [name for name in splits[split] if name.startswith(forbidden)]
            if leaked:
                raise RuntimeError(f"{forbidden} frames found in {split}: {leaked[:3]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verified-only", action="store_true", help="Exclude pending frames instead of waiting for labels")
    args = parser.parse_args()
    if V4_DATASET.exists():
        raise FileExistsError(
            f"{V4_DATASET} already exists. "
            "The original dataset was not modified. "
            "Rename or remove only yolo_ball_dataset_v4 if you want to rebuild it."
        )

    keys = training_keys()
    original = {split: _original_split(split) for split in ("train", "val", "test")}
    frames = list_all_extracted_frames(keys)
    status = read_all_status(keys)
    groups = _delivery_groups(frames, status, args.verified_only)

    per_video: dict[str, list[int]] = {}
    for video, delivery_id in groups:
        per_video.setdefault(video, []).append(delivery_id)
    for video in per_video:
        per_video[video].sort()

    holdout: dict[str, set[int]] = {
        video: set(_holdout_ids(ids)) for video, ids in per_video.items()
    }

    report = []
    for split, images in original.items():
        for image in images:
            _copy_pair(image, _original_label(image, split), split)
            report.append(
                {"split": split, "video": "existing", "delivery_id": "", "image": image.name}
            )

    for video in sorted(per_video):
        for delivery_id in per_video[video]:
            target = "val" if delivery_id in holdout[video] else "train"
            for frame in groups[(video, delivery_id)]:
                name = integrated_stem(video, delivery_id, frame["frame"]) + ".jpg"
                _copy_pair(frame["image"], frame["verified"], target, name)
                if target == "val":
                    _copy_pair(frame["image"], frame["verified"], "new_val", name)
                report.append(
                    {
                        "split": target,
                        "video": video,
                        "delivery_id": delivery_id,
                        "image": name,
                    }
                )

    for split in ("new_val",):
        (V4_DATASET / "images" / split).mkdir(parents=True, exist_ok=True)
        (V4_DATASET / "labels" / split).mkdir(parents=True, exist_ok=True)

    _write_yaml("data.yaml", "val")
    _write_yaml("new_val.yaml", "new_val")
    _check_integrity()

    report_path = V4_DATASET / "split_manifest.csv"
    with report_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["split", "video", "delivery_id", "image"])
        writer.writeheader()
        writer.writerows(report)

    print("New dataset:", V4_DATASET)
    print("Original dataset was not modified:", ORIGINAL_DATASET)
    print(
        f"Existing images copied: train {len(original['train'])}, "
        f"val {len(original['val'])}, test {len(original['test'])}"
    )
    for video in sorted(per_video):
        train_ids = [d for d in per_video[video] if d not in holdout[video]]
        print(f"{video}: train deliveries {train_ids}, validation deliveries {sorted(holdout[video])}")
    print("Test split remains the original 58 images. No test video was read.")
    print("Training has not started.")
    print("After you approve: python data_prep/train_ball_v4.py --approve")


if __name__ == "__main__":
    main()
