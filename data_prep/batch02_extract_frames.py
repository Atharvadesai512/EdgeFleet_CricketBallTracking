"""Sample about 8 frames per second from marked deliveries.

Reads delivery_windows.csv for one training video, refuses test and reserved
clips, and never scans a whole video into the dataset. Floodlight glare is
kept. Exact duplicate frames and a covered lens are skipped.

    python data_prep/batch02_extract_frames.py --video turf
"""

from __future__ import annotations

import argparse
import csv

import cv2
import numpy as np

from batch02_common import (
    TARGET_FPS,
    JPEG_QUALITY,
    VIDEOS,
    delivery_folder,
    extract_manifest_path,
    frame_name,
    frames_root,
    list_extracted_frames,
    out_of_segments,
    read_status,
    read_windows,
    require_train,
    spec,
    windows_csv,
    write_status,
)


def _covered_lens(frame: np.ndarray) -> bool:
    """True when the centre of the frame is dark and flat (lens blocked)."""
    height, width = frame.shape[:2]
    crop = frame[int(height * 0.25): int(height * 0.75), int(width * 0.25): int(width * 0.75)]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(gray.mean()) < 12.0 and float(gray.std()) < 8.0


def _small_gray(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)


def _sample_indexes(start: int, end: int, fps: float) -> list[int]:
    interval = fps / TARGET_FPS
    if interval <= 0:
        raise RuntimeError("Invalid sample interval")
    indexes = []
    cursor = float(start)
    while cursor <= end + 1e-6:
        index = int(round(cursor))
        index = min(max(index, start), end)
        if not indexes or index != indexes[-1]:
            indexes.append(index)
        cursor += interval
    return indexes


def _check_windows(key: str, windows: list[dict], total_frames: int) -> None:
    previous_end = -1
    for row in sorted(windows, key=lambda item: item["start_frame"]):
        start = row["start_frame"]
        end = row["end_frame"]
        if start < 0 or end >= total_frames or end <= start:
            raise RuntimeError(
                f"Delivery {row['delivery_id']} has an invalid range "
                f"{start}-{end} for a video of {total_frames} frames."
            )
        if start <= previous_end:
            raise RuntimeError(
                f"Delivery {row['delivery_id']} overlaps an earlier window. "
                "Fix delivery_windows.csv before extracting."
            )
        if out_of_segments(key, start_seconds=row["start_seconds"], end_seconds=row["end_seconds"]):
            allowed = ", ".join(f"{low:.1f}-{high:.1f}s" for low, high in spec(key).segments)
            raise RuntimeError(
                f"Delivery {row['delivery_id']} is outside the allowed segments ({allowed})."
            )
        previous_end = end


def _manifest(key: str, delivery_id, frame, fps, filename, action, reason) -> dict:
    return {
        "delivery_id": delivery_id,
        "frame": frame,
        "time_seconds": round(frame / fps, 3),
        "filename": filename,
        "action": action,
        "reason": reason,
        "video": spec(key).key,
    }


def _write_manifest(key: str, rows: list[dict]) -> None:
    path = extract_manifest_path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["delivery_id", "frame", "time_seconds", "filename", "action", "reason", "video"],
        )
        writer.writeheader()
        writer.writerows(rows)


def _refresh_status(key: str, previous: dict[tuple[int, int], str]) -> None:
    rows = []
    for frame in list_extracted_frames(key):
        status_key = (frame["delivery_id"], frame["frame"])
        rows.append(
            {
                "delivery_id": frame["delivery_id"],
                "frame": frame["frame"],
                "image": frame["image"].name,
                "status": previous.get(status_key, "pending"),
            }
        )
    write_status(key, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 8 fps frames from marked deliveries")
    parser.add_argument("--video", required=True, choices=sorted(VIDEOS))
    args = parser.parse_args()
    key = args.video
    video = require_train(key)

    if not windows_csv(key).is_file():
        raise RuntimeError(
            f"{windows_csv(key)} is missing. Mark deliveries first: "
            f"python data_prep/batch02_mark_deliveries.py --video {key}"
        )
    windows = read_windows(key)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)

    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if fps <= 0 or total <= 0:
        raise RuntimeError("Invalid video metadata")

    print(f"Video: {spec(key).filename} (role={spec(key).role})")
    print(f"Resolution: {width}x{height}  FPS: {fps:.3f}  frames: {total}")
    print(f"Duration: {total / fps:.1f}s")
    if not windows:
        raise RuntimeError(
            f"{windows_csv(key)} has no deliveries. "
            f"Mark start and end times with batch02_mark_deliveries.py --video {key}. "
            "The full video is not extracted."
        )
    print(f"Marked deliveries: {len(windows)}")
    print(f"Sample rate during deliveries: {TARGET_FPS:.0f} fps")
    _check_windows(key, windows, total)

    existing_status = read_status(key)
    manifest_rows = []
    saved = 0
    skipped = 0

    cap = cv2.VideoCapture(str(video))
    for window in windows:
        delivery_id = window["delivery_id"]
        indexes = _sample_indexes(window["start_frame"], window["end_frame"], fps)
        folder = delivery_folder(key, delivery_id)
        folder.mkdir(parents=True, exist_ok=True)
        previous = None
        kept_here = 0

        for index in indexes:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            filename = frame_name(index)
            destination = folder / filename
            if not ok or frame is None:
                manifest_rows.append(
                    _manifest(key, delivery_id, index, fps, filename, "skipped", "unreadable")
                )
                skipped += 1
                continue

            reason = ""
            if _covered_lens(frame):
                reason = "camera_blocked"
            else:
                small = _small_gray(frame)
                if previous is not None and float(np.mean(cv2.absdiff(small, previous))) < 1.0:
                    reason = "near_duplicate"
                else:
                    previous = small

            if reason:
                manifest_rows.append(
                    _manifest(key, delivery_id, index, fps, filename, "skipped", reason)
                )
                skipped += 1
                continue

            if not destination.exists():
                ok = cv2.imwrite(
                    str(destination),
                    frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
                )
                if not ok:
                    raise RuntimeError(f"Failed to write {destination}")
            manifest_rows.append(_manifest(key, delivery_id, index, fps, filename, "kept", ""))
            kept_here += 1
            saved += 1

        print(f"Delivery {delivery_id}: kept {kept_here} of {len(indexes)} sampled frames")

    cap.release()
    frames_root(key).mkdir(parents=True, exist_ok=True)
    _write_manifest(key, manifest_rows)
    _refresh_status(key, existing_status)

    print("\nExtraction finished")
    print("Kept frames:", saved)
    print("Skipped samples:", skipped)
    print("Frames folder:", frames_root(key))
    print(f"Next: python data_prep/batch02_draft_labels.py --video {key}")


if __name__ == "__main__":
    main()
