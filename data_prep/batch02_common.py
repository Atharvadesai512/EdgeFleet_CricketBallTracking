"""Shared paths for the batch_02 turf preparation workflow.

Videos are declared once in VIDEOS. Each entry carries a role:

    train     may be marked, extracted, labeled and trained on
    test      reserved for the final evaluation, never processed during development
    reserved  kept out of both sides (duplicate footage of the training video)

Every entry point calls require_train(key) before opening a video file, so a
test or reserved clip cannot be read by accident. All artifacts live under
new_dataset/batch_02_prep/<video key>/ so several training videos can be
prepared with the same scripts.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

VIDEO_DIR = ROOT / "datasets" / "new dataset" / "videos" / "batch_02"
PREP_ROOT = ROOT / "new_dataset" / "batch_02_prep"


@dataclass(frozen=True)
class VideoSpec:
    key: str
    filename: str
    role: str
    segments: tuple[tuple[float, float], ...]
    note: str


# Recording times are taken from the mp4 creation_time tags:
#   turf   2026-11-20T19:02:55Z + 377 s  -> ends 19:09:12Z
#   turf2  2026-11-20T19:06:52Z + 120 s  -> entirely inside turf
#   turf3  2026-11-20T19:11:00Z + 244 s  -> starts after turf ends
VIDEOS: dict[str, VideoSpec] = {
    "turf": VideoSpec(
        key="turf",
        filename="turf.mp4",
        role="train",
        # 232 s is where the reserved turf2 recording starts (minus margin).
        segments=((0.0, 232.0),),
        note=(
            "hand-held from the batting end, 1920x1080 60 fps, night floodlights, "
            "heavy glare. Everything after 232 s overlaps turf2 and is excluded."
        ),
    ),
    "turf2": VideoSpec(
        key="turf2",
        filename="turf2.mp4",
        role="reserved",
        segments=((0.0, 119.7),),
        note=(
            "second hand-held angle of the same deliveries that turf.mp4 shows "
            "between about 237 s and 357 s. Never trained on and never used as "
            "an unseen test either, because its content is inside turf.mp4."
        ),
    ),
    "turf3": VideoSpec(
        key="turf3",
        filename="turf3.mp4",
        role="test",
        segments=((0.0, 243.9),),
        note=(
            "separate recording started 108 s after turf.mp4 ended: same venue and "
            "night, no shared deliveries. Locked for the final evaluation."
        ),
    ),
}

TRAIN_KEYS: list[str] = [key for key, spec in VIDEOS.items() if spec.role == "train"]
TEST_KEYS: list[str] = [key for key, spec in VIDEOS.items() if spec.role == "test"]
RESERVED_KEYS: list[str] = [key for key, spec in VIDEOS.items() if spec.role == "reserved"]
GUARDED_KEYS: list[str] = TEST_KEYS + RESERVED_KEYS

ORIGINAL_DATASET = ROOT / "new_dataset" / "yolo_ball_dataset"
V4_DATASET = ROOT / "new_dataset" / "yolo_ball_dataset_v4"
MODEL_V2 = ROOT / "models" / "ball_v2_best.pt"
MODEL_V3 = ROOT / "models" / "ball_v3_960_best.pt"

TARGET_FPS = 8.0
JPEG_QUALITY = 95
DRAFT_CONF = 0.10

EXPECTED_COUNTS = {"train": 213, "val": 37, "test": 58}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

WINDOW_FIELDS = [
    "delivery_id",
    "start_frame",
    "end_frame",
    "start_seconds",
    "end_seconds",
]


def spec(key: str) -> VideoSpec:
    try:
        return VIDEOS[key]
    except KeyError as error:
        known = ", ".join(VIDEOS)
        raise RuntimeError(f"Unknown video {key!r}. Known videos: {known}") from error


def video_path(key: str) -> Path:
    return VIDEO_DIR / spec(key).filename


def training_keys(keys: list[str] | None = None) -> list[str]:
    """Resolve a requested key list, refusing anything that is not trainable."""
    if keys is None or not keys:
        return list(TRAIN_KEYS)
    resolved = []
    for key in keys:
        item = spec(key)
        if item.role != "train":
            raise RuntimeError(
                f"{item.filename} is role={item.role!r} and must not be processed. "
                f"Trainable videos: {', '.join(TRAIN_KEYS)}"
            )
        resolved.append(key)
    return resolved


def require_train(key: str) -> Path:
    """Return the video file for a train-role key, or refuse."""
    item = spec(key)
    if item.role != "train":
        raise RuntimeError(
            f"{item.filename} is reserved (role={item.role!r}). It must not be "
            "extracted, predicted, annotated, or used for training."
        )
    path = VIDEO_DIR / item.filename
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def assert_no_test_contamination(text: str, source: str) -> None:
    """Refuse any config or manifest that names a test or reserved clip."""
    lowered = text.lower()
    for key in GUARDED_KEYS:
        name = spec(key).filename.lower()
        if name in lowered or f"{key}_delivery" in lowered:
            raise RuntimeError(
                f"{source} references {name}, which is reserved for the final "
                "evaluation. Remove it."
            )


def out_of_segments(key: str, start_seconds: float, end_seconds: float) -> bool:
    """True when a window is not fully inside one allowed segment."""
    item = spec(key)
    return not any(
        start_seconds >= low - 1e-6 and end_seconds <= high + 1e-6
        for low, high in item.segments
    )


# --- per video artifact paths -------------------------------------------------


def prep_dir(key: str) -> Path:
    return PREP_ROOT / spec(key).key


def windows_csv(key: str) -> Path:
    return prep_dir(key) / "delivery_windows.csv"


def frames_root(key: str) -> Path:
    return prep_dir(key) / "delivery_frames"


def draft_root(key: str) -> Path:
    return prep_dir(key) / "draft_labels"


def verified_root(key: str) -> Path:
    return prep_dir(key) / "verified_labels"


def review_status_path(key: str) -> Path:
    return prep_dir(key) / "review_status.csv"


def draft_predictions_path(key: str) -> Path:
    return prep_dir(key) / "draft_predictions.csv"


def no_detection_path(key: str) -> Path:
    return prep_dir(key) / "frames_with_no_detection.csv"


def extract_manifest_path(key: str) -> Path:
    return prep_dir(key) / "extract_manifest.csv"


def delivery_folder(key: str, delivery_id: int) -> Path:
    return frames_root(key) / f"delivery_{int(delivery_id):03d}"


def frame_name(frame_index: int) -> str:
    return f"frame_{int(frame_index):06d}.jpg"


def integrated_stem(key: str, delivery_id: int, frame_index: int) -> str:
    return f"{spec(key).key}_delivery_{int(delivery_id):03d}_frame_{int(frame_index):06d}"


# --- delivery windows ---------------------------------------------------------


def read_windows(key: str) -> list[dict]:
    path = windows_csv(key)
    if not path.is_file():
        raise FileNotFoundError(
            f"No delivery windows at {path}. "
            f"Run python data_prep/batch02_mark_deliveries.py --video {key} and "
            "mark start/end of each delivery. The whole video is never extracted."
        )
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    windows = []
    seen = set()
    for row in rows:
        delivery_id = int(row["delivery_id"])
        if delivery_id in seen:
            raise RuntimeError(f"Duplicate delivery_id {delivery_id} in {path}")
        seen.add(delivery_id)
        start_seconds = float(row["start_seconds"])
        end_seconds = float(row["end_seconds"])
        if end_seconds <= start_seconds:
            raise RuntimeError(f"Delivery {delivery_id} in {path} ends before it starts")
        if out_of_segments(key, start_seconds, end_seconds):
            allowed = ", ".join(f"{low:.1f}-{high:.1f}s" for low, high in spec(key).segments)
            raise RuntimeError(
                f"Delivery {delivery_id} ({start_seconds:.1f}-{end_seconds:.1f}s) is "
                f"outside the allowed segments for {key} ({allowed})."
            )
        windows.append(
            {
                "delivery_id": delivery_id,
                "start_frame": int(row["start_frame"]),
                "end_frame": int(row["end_frame"]),
                "start_seconds": start_seconds,
                "end_seconds": end_seconds,
            }
        )
    windows.sort(key=lambda item: item["delivery_id"])
    return windows


def write_windows(key: str, windows: list[dict]) -> None:
    path = windows_csv(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=WINDOW_FIELDS)
        writer.writeheader()
        for row in windows:
            writer.writerow(
                {
                    "delivery_id": int(row["delivery_id"]),
                    "start_frame": int(row["start_frame"]),
                    "end_frame": int(row["end_frame"]),
                    "start_seconds": round(float(row["start_seconds"]), 3),
                    "end_seconds": round(float(row["end_seconds"]), 3),
                }
            )


# --- extracted frames, labels and review state --------------------------------


def list_extracted_frames(key: str) -> list[dict]:
    frames = []
    root = frames_root(key)
    if not root.is_dir():
        return frames
    for folder in sorted(root.glob("delivery_*")):
        if not folder.is_dir():
            continue
        delivery_id = int(folder.name.split("_")[-1])
        for image in sorted(folder.glob("frame_*.jpg")):
            frame_index = int(image.stem.split("_")[-1])
            frames.append(
                {
                    "video": spec(key).key,
                    "delivery_id": delivery_id,
                    "frame": frame_index,
                    "image": image,
                    "draft": draft_root(key) / folder.name / f"{image.stem}.txt",
                    "verified": verified_root(key) / folder.name / f"{image.stem}.txt",
                }
            )
    return frames


def list_all_extracted_frames(keys: list[str] | None = None) -> list[dict]:
    frames: list[dict] = []
    for key in training_keys(keys):
        frames.extend(list_extracted_frames(key))
    return frames


def read_status(key: str) -> dict[tuple[int, int], str]:
    status = {}
    path = review_status_path(key)
    if not path.is_file():
        return status
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            status[(int(row["delivery_id"]), int(row["frame"]))] = row["status"]
    return status


def write_status(key: str, rows: list[dict]) -> None:
    path = review_status_path(key)
    if not rows:
        if path.exists():
            path.unlink()
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["delivery_id", "frame", "image", "status"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row[name] for name in fieldnames})


def read_all_status(keys: list[str] | None = None) -> dict[tuple[str, int, int], str]:
    status: dict[tuple[str, int, int], str] = {}
    for key in training_keys(keys):
        for (delivery_id, frame), state in read_status(key).items():
            status[(spec(key).key, delivery_id, frame)] = state
    return status


# --- YOLO helpers -------------------------------------------------------------


def parse_yolo_line(line: str, source: Path) -> tuple[int, float, float, float, float]:
    parts = line.split()
    if len(parts) != 5:
        raise RuntimeError(f"Invalid YOLO label line in {source}: {line!r}")
    cls = int(float(parts[0]))
    xc, yc, bw, bh = (float(part) for part in parts[1:])
    if cls != 0:
        raise RuntimeError(f"Unexpected class {cls} in {source}")
    if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0):
        raise RuntimeError(f"Box center out of range in {source}")
    if not (0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
        raise RuntimeError(f"Box size out of range in {source}")
    return cls, xc, yc, bw, bh


def read_yolo_boxes(path: Path) -> list[tuple[float, float, float, float]]:
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    boxes = []
    for line in text.splitlines():
        if not line.strip():
            continue
        _, xc, yc, bw, bh = parse_yolo_line(line, path)
        boxes.append((xc, yc, bw, bh))
    return boxes


def write_yolo_boxes(path: Path, boxes: list[tuple[float, float, float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"
        for xc, yc, bw, bh in boxes
    ]
    path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")


def count_images(split_dir: Path) -> list[Path]:
    if not split_dir.is_dir():
        return []
    return sorted(
        path
        for path in split_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def progress(key: str, text: str) -> None:
    print(f"[{spec(key).key}] {text}")
