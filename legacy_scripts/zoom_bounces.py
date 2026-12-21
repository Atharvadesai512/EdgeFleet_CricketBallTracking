
import cv2
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent

VIDEO = BASE / "sample_4min.mp4"
CSV = BASE / "results" / "bounce_candidates.csv"
OUTPUT = BASE / "results" / "zoomed_bounces"

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV)

cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise RuntimeError("Video could not be opened")

for _, row in df.dropna(subset=["frame", "x", "y"]).iterrows():

    delivery = int(row["delivery_id"])
    frame_id = int(row["frame"])

    x = int(row["x"])
    y = int(row["y"])

    # Use a larger crop to preserve nearby turf context
    crop_size = 180

    for current_frame in range(frame_id - 2, frame_id + 3):

        cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
        success, frame = cap.read()

        if not success:
            continue

        h, w = frame.shape[:2]

        x1 = max(0, x - crop_size)
        y1 = max(0, y - crop_size)
        x2 = min(w, x + crop_size)
        y2 = min(h, y + crop_size)

        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        crop = cv2.resize(
            crop,
            (720, 720),
            interpolation=cv2.INTER_CUBIC
        )

        cv2.putText(
            crop,
            f"Delivery {delivery} | Frame {current_frame}",
            (15, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        filename = OUTPUT / (
            f"delivery_{delivery:03d}_frame_{current_frame}.jpg"
        )

        cv2.imwrite(str(filename), crop)

cap.release()

print("Completed!")
print("Zoomed frames saved to:", OUTPUT)
