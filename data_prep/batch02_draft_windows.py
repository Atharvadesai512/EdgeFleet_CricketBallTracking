"""Propose delivery windows for a training video from pitch activity.

This never writes delivery_windows.csv. It writes delivery_windows_draft.csv
and, with --preview, one contact sheet per candidate so the windows can be
checked before anything is extracted. Only role=train videos are accepted.

    python data_prep/batch02_draft_windows.py --video turf --preview
"""

from __future__ import annotations

import argparse
import csv

import cv2
import numpy as np

from batch02_common import (
    VIDEOS,
    out_of_segments,
    prep_dir,
    require_train,
    spec,
    windows_csv,
)

STRIDE = 6          # analyse 10 fps
BAND_BOX = (90, 45, 390, 250)   # pitch area in the 480x270 analysis frame
SHAKE_PEAK = 15.0   # above this the whole frame jumps: hand-held shake, not a delivery
MIN_SECONDS = 0.6


def _scores(video_path) -> tuple[np.ndarray, np.ndarray, float]:
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise RuntimeError(f"Could not read fps from {video_path}")
    scores: list[tuple[float, float]] = []
    previous = None
    index = 0
    while True:
        if not cap.grab():
            break
        if index % STRIDE == 0:
            ok, frame = cap.retrieve()
            if ok:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray = cv2.resize(gray, (480, 270), interpolation=cv2.INTER_AREA).astype(np.float32)
                if previous is not None:
                    diff = np.abs(gray - previous)
                    x1, y1, x2, y2 = BAND_BOX
                    band = float(diff[y1:y2, x1:x2].mean())
                    edge = float(
                        np.concatenate(
                            [diff[:, :55].ravel(), diff[:, 425:].ravel(), diff[:20, :].ravel()]
                        ).mean()
                    )
                    # Whole-frame jumps (hand-held shake) score low on the pitch band.
                    scores.append((index / fps, band - 1.6 * edge))
                previous = gray
        index += 1
    cap.release()
    times = np.array([item[0] for item in scores])
    values = np.array([item[1] for item in scores])
    return times, values, fps


def _segments(times: np.ndarray, values: np.ndarray, threshold: float) -> list[tuple[float, float, float]]:
    active = values > threshold
    raw: list[tuple[float, float]] = []
    start = None
    for k, flag in enumerate(active):
        if flag and start is None:
            start = times[k]
        if not flag and start is not None:
            raw.append((start, times[k]))
            start = None
    if start is not None:
        raw.append((start, float(times[-1])))
    merged: list[tuple[float, float]] = []
    for low, high in raw:
        if merged and low - merged[-1][1] < 1.5:
            merged[-1] = (merged[-1][0], high)
        else:
            merged.append((low, high))
    out = []
    for low, high in merged:
        if high - low < MIN_SECONDS:
            continue
        mask = (times >= low - 1e-6) & (times <= high + 1e-6)
        out.append((low, high, float(values[mask].max()) if mask.any() else 0.0))
    return out


def _contact_sheet(video_path, key: str, rows: list[dict]) -> None:
    folder = prep_dir(key) / "window_previews"
    folder.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    for row in rows:
        times = [
            row["start_seconds"],
            (row["start_seconds"] + row["end_seconds"]) / 2,
            row["end_seconds"],
        ]
        tiles = []
        for when in times:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(when * fps)))
            ok, frame = cap.read()
            if not ok:
                continue
            tile = cv2.resize(frame, (512, 288), interpolation=cv2.INTER_AREA)
            cv2.putText(
                tile,
                f"D{row['delivery_id']:03d} {when:.1f}s",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )
            tiles.append(tile)
        if tiles:
            sheet = cv2.hconcat(tiles)
            cv2.imwrite(str(folder / f"delivery_{row['delivery_id']:03d}.jpg"), sheet)
    cap.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Propose delivery windows from pitch activity")
    parser.add_argument("--video", required=True, choices=sorted(VIDEOS))
    parser.add_argument("--preview", action="store_true", help="write one contact sheet per candidate")
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()
    key = args.video
    video = require_train(key)
    config = spec(key)

    print(f"Analysing {config.filename} (role={config.role})")
    times, values, fps = _scores(video)
    threshold = args.threshold if args.threshold is not None else max(1.0, float(np.percentile(values, 85)))

    rows = []
    skipped = []
    for low, high, peak in _segments(times, values, threshold):
        if peak >= SHAKE_PEAK:
            skipped.append((low, high, peak, "camera_shake"))
            continue
        low = max(0.0, low - 0.4)
        high = min(times[-1], high + 0.8)
        if high - low > 8.0:
            skipped.append((low, high, peak, "too_long"))
            continue
        if out_of_segments(key, low, high):
            skipped.append((low, high, peak, "outside_allowed_segment"))
            continue
        rows.append(
            {
                "delivery_id": len(rows) + 1,
                "start_frame": int(round(low * fps)),
                "end_frame": int(round(high * fps)),
                "start_seconds": round(low, 3),
                "end_seconds": round(high, 3),
                "peak_score": round(peak, 2),
            }
        )

    output = prep_dir(key) / "delivery_windows_draft.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["delivery_id", "start_frame", "end_frame", "start_seconds", "end_seconds", "peak_score"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"threshold {threshold:.2f}: {len(rows)} candidate deliveries, {len(skipped)} skipped")
    for row in rows:
        print(
            f"  D{row['delivery_id']:03d}  {row['start_seconds']:7.2f}-{row['end_seconds']:7.2f}s"
            f"  ({row['end_seconds'] - row['start_seconds']:5.2f}s)  peak={row['peak_score']:5.2f}"
        )
    for low, high, peak, reason in skipped:
        print(f"  skip {low:7.2f}-{high:7.2f}s peak={peak:6.2f}  {reason}")

    if args.preview and rows:
        _contact_sheet(video, key, rows)
        print("contact sheets:", prep_dir(key) / "window_previews")

    print(f"\nDraft windows: {output}")
    print(f"Real windows untouched: {windows_csv(key)}")
    print("Check the contact sheets, then copy the confirmed rows with:")
    print(f"  python data_prep/batch02_mark_deliveries.py --video {key}")


if __name__ == "__main__":
    main()
