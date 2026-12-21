import cv2
from pathlib import Path

VIDEO = "sample_4min.mp4"
OUTPUT = Path("results/hybrid_detection/delivery_11_inspection")

OUTPUT.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(VIDEO)

if not cap.isOpened():
    raise RuntimeError("Cannot open video")

# Compare old candidate 2988 and hybrid candidate 3000
for frame_number in range(2983, 3006):

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, frame = cap.read()

    if not success:
        continue

    cv2.putText(
        frame,
        f"Frame {frame_number}",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 255, 255),
        3
    )

    cv2.imwrite(
        str(OUTPUT / f"frame_{frame_number}.jpg"),
        frame
    )

cap.release()

print("Saved frames to:", OUTPUT.resolve())