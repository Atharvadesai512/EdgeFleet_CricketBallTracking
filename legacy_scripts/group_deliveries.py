
import csv
import shutil
from pathlib import Path

BASE = Path("new_dataset")
FRAMES = BASE / "frames_10fps"
CSV_FILE = BASE / "delivery_windows.csv"
OUTPUT = BASE / "delivery_frames"

OUTPUT.mkdir(parents=True, exist_ok=True)

# Original video FPS (used to interpret frame numbers)
import cv2
cap = cv2.VideoCapture("sample_4min.mp4")
if not cap.isOpened():
    raise FileNotFoundError("sample_4min.mp4")

fps = cap.get(cv2.CAP_PROP_FPS)
cap.release()

if not FRAMES.exists():
    raise FileNotFoundError(FRAMES)

# Filenames contain original video frame numbers
images = sorted(
    FRAMES.glob("frame_*.jpg"),
    key=lambda p: int(p.stem.split("_")[-1])
)

print("Available frames:", len(images))
print("Original FPS:", fps)

with open(CSV_FILE, newline="") as f:
    deliveries = list(csv.DictReader(f))

total_copied = 0

for delivery in deliveries:
    delivery_id = int(delivery["delivery_id"])
    start = int(delivery["start_frame"])
    end = int(delivery["end_frame"])

    folder = OUTPUT / f"delivery_{delivery_id:03d}"
    folder.mkdir(parents=True, exist_ok=True)

    selected = [
        img for img in images
        if start <= int(img.stem.split("_")[-1]) <= end
    ]

    for img in selected:
        shutil.copy2(img, folder / img.name)

    total_copied += len(selected)

    print(
        f"Delivery {delivery_id}: "
        f"{len(selected)} frames"
    )

print("\nGROUPING COMPLETED")
print("Deliveries:", len(deliveries))
print("Total copied frames:", total_copied)
print("Output:", OUTPUT.resolve())
