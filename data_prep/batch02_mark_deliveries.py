"""Mark delivery start and end times on a training video.

Same controls as legacy_scripts/mark_deliveries.py, restricted to the video
registry in batch02_common. Writes only
new_dataset/batch_02_prep/<video>/delivery_windows.csv.

Nothing is extracted until batch02_extract_frames.py is run.

    python data_prep/batch02_mark_deliveries.py --video turf
"""

from __future__ import annotations

import argparse

import cv2

from batch02_common import (
    VIDEOS,
    out_of_segments,
    read_windows,
    require_train,
    spec,
    video_path,
    windows_csv,
    write_windows,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mark deliveries on a training video")
    parser.add_argument(
        "--video",
        required=True,
        choices=sorted(VIDEOS),
        help="Registry key of the video to mark. Only role=train is accepted.",
    )
    args = parser.parse_args()
    key = args.video
    video = require_train(key)
    config = spec(key)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)

    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or total <= 0:
        raise RuntimeError(f"Could not read video metadata from {video}")

    print(f"Video: {video}")
    print(f"Resolution: {width}x{height}  FPS: {fps:.3f}  Frames: {total}")
    print(f"Duration: {total / fps / 60:.2f} min")
    allowed = ", ".join(f"{low:.1f}-{high:.1f}s" for low, high in config.segments)
    print(f"Allowed segments: {allowed}")
    print(f"Notes: {config.note}")
    print()
    print("SPACE = pause/play | S = start of a delivery | E = end of a delivery")
    print("A / D = back / forward 1 second | Z / C = back / forward 5 seconds | Q = quit")
    print("Mark only real deliveries. A window must sit inside one allowed segment.")

    path = windows_csv(key)
    if path.is_file():
        deliveries = read_windows(key)
        print(f"Loaded {len(deliveries)} existing windows from {path}")
    else:
        deliveries = []

    start_frame = None
    paused = True
    frame_number = 0
    need_seek = True

    while 0 <= frame_number < total:
        if need_seek:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            need_seek = False
        ok, frame = cap.read()
        if not ok:
            break

        display = cv2.resize(frame, (960, 540))
        timestamp = frame_number / fps
        blocked = out_of_segments(key, timestamp, timestamp)
        cv2.putText(
            display,
            f"Time {timestamp:.1f}s  frame {frame_number}  deliveries {len(deliveries)}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
        if blocked:
            cv2.putText(
                display,
                f"OUTSIDE ALLOWED SEGMENT ({allowed}) - do not mark here",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )
        if start_frame is not None:
            cv2.putText(
                display,
                f"DELIVERY STARTED at frame {start_frame}",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
        cv2.imshow(f"Mark deliveries on {config.filename}", display)
        key_press = cv2.waitKey(0 if paused else max(1, int(1000 / fps))) & 0xFF

        if key_press == ord("q"):
            break
        if key_press == 32:
            paused = not paused
            continue
        if key_press == ord("s"):
            if blocked:
                print(f"{timestamp:.1f}s is outside the allowed segments. Not marked.")
                continue
            start_frame = frame_number
            paused = True
            print(f"Start: {timestamp:.2f}s (frame {frame_number})")
            continue
        if key_press == ord("e"):
            if start_frame is None or frame_number <= start_frame:
                print("Press S on the first frame of the delivery, then E after it.")
                paused = True
                continue
            start_seconds = start_frame / fps
            end_seconds = frame_number / fps
            if out_of_segments(key, start_seconds, end_seconds):
                print(
                    f"{start_seconds:.2f}-{end_seconds:.2f}s leaves the allowed "
                    f"segments ({allowed}). Not saved."
                )
                start_frame = None
                paused = True
                continue
            delivery_id = (max(row["delivery_id"] for row in deliveries) + 1) if deliveries else 1
            row = {
                "delivery_id": delivery_id,
                "start_frame": start_frame,
                "end_frame": frame_number,
                "start_seconds": start_seconds,
                "end_seconds": end_seconds,
            }
            deliveries.append(row)
            write_windows(key, deliveries)
            print(
                f"Saved delivery {delivery_id}: "
                f"{row['start_seconds']:.2f}s to {row['end_seconds']:.2f}s"
            )
            start_frame = None
            paused = True
            continue
        if key_press in {ord("a"), ord("d"), ord("z"), ord("c")}:
            step = round(fps) if key_press in {ord("a"), ord("d")} else round(fps * 5)
            if key_press in {ord("a"), ord("z")}:
                frame_number = max(0, frame_number - step)
            else:
                frame_number = min(total - 1, frame_number + step)
            paused = True
            need_seek = True
            continue

        if not paused:
            frame_number += 1
            if frame_number >= total:
                break

    cap.release()
    cv2.destroyAllWindows()
    if start_frame is not None:
        print("An open delivery had no end mark, so it was not saved.")
    if deliveries:
        write_windows(key, deliveries)
    print(f"\n{len(deliveries)} deliveries in {windows_csv(key)}")
    print(f"Next: python data_prep/batch02_extract_frames.py --video {key}")


if __name__ == "__main__":
    main()
