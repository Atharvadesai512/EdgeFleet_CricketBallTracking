
import cv2
import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent

VIDEO = BASE / "sample_4min.mp4"

CSV = (
    BASE / "results" / "hybrid_detection"
    / "hybrid_bounce_candidates.csv"
)

OUTPUT = (
    BASE / "results" / "hybrid_detection"
    / "bounce_verification"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV)
cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO}")

saved = 0

for _, row in df.dropna(subset=["frame"]).iterrows():

    delivery_id = int(row["delivery_id"])
    center = int(row["frame"])

    candidate_x = float(row["x"])
    candidate_y = float(row["y"])

    images = []

    for frame_id in range(center - 2, center + 3):

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        success, frame = cap.read()

        if not success:
            continue

        original_h, original_w = frame.shape[:2]

        # Mark the estimated ball location on the candidate frame
        if frame_id == center:
            cv2.circle(
                frame,
                (int(candidate_x), int(candidate_y)),
                18,
                (0, 0, 255),
                3
            )

            cv2.putText(
                frame,
                "HYBRID CANDIDATE",
                (30, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        # Resize while preserving aspect ratio
        width = 480
        height = round(original_h * width / original_w)

        frame = cv2.resize(frame, (width, height))

        cv2.putText(
            frame,
            f"Frame {frame_id}",
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        images.append(frame)

    if len(images) != 5:
        print(f"Skipped delivery {delivery_id}: missing frames")
        continue

    sheet = np.hstack(images)

    filename = OUTPUT / f"delivery_{delivery_id:03d}.jpg"

    cv2.imwrite(str(filename), sheet)

    print(f"Saved: {filename.name}")
    saved += 1

cap.release()

print("\nHYBRID BOUNCE VERIFICATION COMPLETED")
print("------------------------------------")
print(f"Images created: {saved}")
print("Output folder:", OUTPUT)
