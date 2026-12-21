"""Make a second labeling batch near confirmed balls in the mixed YouTube batch.

Uses only training-source annotations from an exported, fixed dataset ZIP. The
first batch's exact sampled source frames are excluded to avoid repeat work.
Every new frame still needs a human ball/no-ball label.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import subprocess
import zipfile

import cv2


PROJECT = Path(__file__).resolve().parents[1]
EXPORT = PROJECT / "datasets/ball_annotations/archives/ball_dataset_7f5c34fb.zip"
FIRST_MANIFEST = PROJECT / "datasets/ball_annotations/batches/youtube_mixed_20261210/manifest.json"
SOURCE_1 = Path(r"C:\Temp\yt1_source.mp4")
SOURCE_2_DIR = Path(r"C:\Temp")
BATCH = PROJECT / "datasets/ball_annotations/batches/youtube_ball_focus_20261210"
VIDEO = PROJECT / "sessions/videos/youtube_ball_focus_20261210.mp4"
WIDTH, HEIGHT, OUTPUT_FPS = 1920, 1080, 2


def main() -> None:
    original = json.loads(FIRST_MANIFEST.read_text(encoding="utf-8"))
    first_entries = {entry["mixed_frame"]: entry for entry in original["entries"]}
    seen_before = {(entry["source"], entry["source_frame"])
                   for entry in original["entries"]}
    with zipfile.ZipFile(EXPORT) as archive:
        rows = [json.loads(line) for line in archive.read("ball_dataset/annotations.jsonl").decode().splitlines()
                if line.strip()]
    anchors = [first_entries[row["frame"]] for row in rows
               if row.get("video_id") == original["annotation_video_id"] and row.get("kind") == "ball"]
    if len(anchors) < 1:
        raise RuntimeError("No confirmed ball labels in the first batch")

    first = cv2.VideoCapture(str(SOURCE_1))
    first_fps = first.get(cv2.CAP_PROP_FPS)
    first_count = int(first.get(cv2.CAP_PROP_FRAME_COUNT))
    if not first.isOpened() or first_fps <= 0:
        raise RuntimeError("Could not open the first source video")
    starts = sorted({entry["source_window_start_s"] for entry in anchors
                     if entry["source"] == "CbZnKEH_W-8"})
    second = {start: cv2.VideoCapture(str(SOURCE_2_DIR / f"yt2_{start}.mp4"))
              for start in starts}
    if any(not cap.isOpened() for cap in second.values()):
        raise RuntimeError("A source window is missing")

    # Nineteen samples around each confirmed ball, at 12 samples/second.
    # Duplicates and frames already labeled in the first batch are omitted.
    candidates = {}
    for anchor in anchors:
        source = anchor["source"]
        start = anchor["source_window_start_s"]
        cap = first if source == "9duxLwif9mI" else second[start]
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for tick in range(-9, 10):
            time_s = anchor["source_time_s"] + tick / 12
            if time_s < 10:
                continue
            local = round((time_s - (start or 0)) * fps)
            if local < 0 or local >= count:
                continue
            global_frame = local if source == "9duxLwif9mI" else round((start + local / fps) * fps)
            if (source, global_frame) in seen_before:
                continue
            exact_time = global_frame / fps
            candidates[(source, global_frame)] = {
                "source": source,
                "source_frame": global_frame,
                "source_time_s": round(exact_time, 4),
                "source_window_start_s": start,
                "window_frame": local,
            }

    streams = {
        source: sorted((entry for entry in candidates.values() if entry["source"] == source),
                       key=lambda entry: entry["source_time_s"])
        for source in ("9duxLwif9mI", "CbZnKEH_W-8")
    }
    ordered = []
    while any(streams.values()):
        for source in streams:
            ordered.extend(streams[source][:10])
            del streams[source][:10]
    if not ordered:
        raise RuntimeError("No new frames available around confirmed ball moments")

    BATCH.mkdir(parents=True, exist_ok=True)
    (BATCH / "frames").mkdir(exist_ok=True)
    VIDEO.parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{WIDTH}x{HEIGHT}",
               "-r", str(OUTPUT_FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-preset", "veryfast", "-crf", "12", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(VIDEO)]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for mixed_frame, entry in enumerate(ordered):
            cap = first if entry["source"] == "9duxLwif9mI" else second[entry["source_window_start_s"]]
            cap.set(cv2.CAP_PROP_POS_FRAMES, entry["window_frame"])
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Could not read {entry['source']} frame {entry['source_frame']}")
            h, w = frame.shape[:2]
            still = BATCH / "frames" / f"{mixed_frame:04d}_{entry['source']}.jpg"
            if not cv2.imwrite(str(still), frame, [cv2.IMWRITE_JPEG_QUALITY, 98]):
                raise RuntimeError(f"Could not save {still}")
            if (w, h) != (WIDTH, HEIGHT):
                frame = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
            assert encoder.stdin is not None
            encoder.stdin.write(frame.tobytes())
            entry.update(mixed_frame=mixed_frame, mixed_time_s=mixed_frame / OUTPUT_FPS,
                         source_width=w, source_height=h,
                         still=str(still.relative_to(BATCH)).replace("\\", "/"))
    finally:
        first.release()
        for cap in second.values():
            cap.release()
        assert encoder.stdin is not None
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("Could not encode focused annotation MP4")

    manifest = {
        "purpose": "Private ball-focused annotation batch; every frame requires a fresh label",
        "annotation_video": str(VIDEO),
        "annotation_video_id": f"upload:{VIDEO.name}",
        "frames": len(ordered), "fps": OUTPUT_FPS,
        "skip_intro_before_s": 10,
        "based_on_export": EXPORT.name,
        "confirmed_ball_anchors": Counter(anchor["source"] for anchor in anchors),
        "sampling": "At 12 samples/second within 0.75 seconds of each confirmed ball; old frames excluded",
        "sources": original["sources"],
        "entries": ordered,
    }
    (BATCH / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Created {VIDEO}: {len(ordered)} new frames; "
          f"{dict(Counter(entry['source'] for entry in ordered))}")


if __name__ == "__main__":
    main()
