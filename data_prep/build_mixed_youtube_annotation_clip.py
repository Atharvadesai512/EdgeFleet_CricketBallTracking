"""Build the December 10 mixed annotation batch from two user-provided clips.

The resulting MP4 is only an annotation surface. Its manifest maps every frame
back to a source recording, so a later export can preserve recording provenance.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import cv2


PROJECT = Path(__file__).resolve().parents[1]
WINDOW_STARTS = (10, 225, 440, 655, 870, 1085, 1300, 1515, 1730, 1945)
SOURCE_1 = Path(r"C:\Temp\yt1_source.mp4")
SOURCE_2 = Path(r"C:\Temp")
BATCH = PROJECT / "datasets/ball_annotations/batches/youtube_mixed_20261210"
VIDEO = PROJECT / "sessions/videos/youtube_mixed_20261210.mp4"
WIDTH, HEIGHT, OUTPUT_FPS = 1920, 1080, 2


def read_frame(cap: cv2.VideoCapture, number: int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, number)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"Could not read source frame {number}")
    return frame


def main() -> None:
    BATCH.mkdir(parents=True, exist_ok=True)
    (BATCH / "frames").mkdir(exist_ok=True)
    VIDEO.parent.mkdir(parents=True, exist_ok=True)
    if not SOURCE_1.is_file():
        raise FileNotFoundError(SOURCE_1)
    for start in WINDOW_STARTS:
        if not (SOURCE_2 / f"yt2_{start}.mp4").is_file():
            raise FileNotFoundError(SOURCE_2 / f"yt2_{start}.mp4")

    first = cv2.VideoCapture(str(SOURCE_1))
    first_fps = first.get(cv2.CAP_PROP_FPS)
    first_count = int(first.get(cv2.CAP_PROP_FRAME_COUNT))
    if not first.isOpened() or first_fps <= 0:
        raise RuntimeError("Could not open the first source")
    windows = [cv2.VideoCapture(str(SOURCE_2 / f"yt2_{start}.mp4")) for start in WINDOW_STARTS]
    if any(not cap.isOpened() for cap in windows):
        raise RuntimeError("Could not open a source window")

    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{WIDTH}x{HEIGHT}",
        "-r", str(OUTPUT_FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-preset", "veryfast", "-crf", "12", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(VIDEO),
    ]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    entries = []

    def add(frame, source: str, source_frame: int, source_time: float,
            window_start: int | None = None) -> None:
        index = len(entries)
        still = BATCH / "frames" / f"{index:04d}_{source}.jpg"
        if not cv2.imwrite(str(still), frame, [cv2.IMWRITE_JPEG_QUALITY, 98]):
            raise RuntimeError(f"Could not save {still}")
        h, w = frame.shape[:2]
        if (w, h) != (WIDTH, HEIGHT):
            frame = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
        assert encoder.stdin is not None
        encoder.stdin.write(frame.tobytes())
        entries.append({
            "mixed_frame": index,
            "mixed_time_s": index / OUTPUT_FPS,
            "source": source,
            "source_frame": source_frame,
            "source_time_s": round(source_time, 4),
            "source_window_start_s": window_start,
            "source_width": w,
            "source_height": h,
            "still": str(still.relative_to(BATCH)).replace("\\", "/"),
        })

    try:
        # Ten 10-frame blocks from each source, alternating in the viewing clip.
        # Source 1 spans 10.0 to 64.45 seconds. Source 2 uses ten evenly spaced
        # 5-second windows, with two samples per second in each window.
        for block, (start, cap) in enumerate(zip(WINDOW_STARTS, windows)):
            for j in range(10):
                time_s = 10 + (block * 10 + j) * 0.55
                frame_no = min(first_count - 1, round(time_s * first_fps))
                add(read_frame(first, frame_no), "9duxLwif9mI", frame_no,
                    frame_no / first_fps)
            window_fps = cap.get(cv2.CAP_PROP_FPS)
            window_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if window_fps <= 0 or window_count < 270:
                raise RuntimeError(f"Unexpected video window at {start}s")
            for j in range(10):
                local_frame = min(window_count - 1, round(j * 0.5 * window_fps))
                add(read_frame(cap, local_frame), "CbZnKEH_W-8",
                    round((start + local_frame / window_fps) * window_fps),
                    start + local_frame / window_fps, start)
    finally:
        first.release()
        for cap in windows:
            cap.release()
        assert encoder.stdin is not None
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("Could not encode the mixed annotation MP4")

    manifest = {
        "purpose": "Private, manually labeled detector examples; one still per frame",
        "annotation_video": str(VIDEO),
        "annotation_video_id": f"upload:{VIDEO.name}",
        "frames": len(entries),
        "fps": OUTPUT_FPS,
        "skip_intro_before_s": 10,
        "sources": {
            "9duxLwif9mI": {
                "url": "https://youtu.be/9duxLwif9mI",
                "title": "Shanawaz khan 5 ball 5 sixes turf cricket side net out",
                "recording_group": "youtube_9duxLwif9mI",
            },
            "CbZnKEH_W-8": {
                "url": "https://youtu.be/CbZnKEH_W-8",
                "title": "Force Field 5 Over Underarm Turf Match",
                "recording_group": "youtube_CbZnKEH_W-8",
            },
        },
        "sampling": {
            "first": "100 frames at 0.55-second intervals, from 10 seconds onward",
            "second": "10 evenly spaced five-second windows, 10 frames each",
            "second_window_starts_s": list(WINDOW_STARTS),
            "ordering": "Alternating 10-frame blocks from each source",
        },
        "entries": entries,
    }
    (BATCH / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Created {VIDEO} ({len(entries)} frames) and {BATCH / 'manifest.json'}")


if __name__ == "__main__":
    main()
