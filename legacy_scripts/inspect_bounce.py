
import cv2
from pathlib import Path

VIDEO = "sample_4min.mp4"
OUTPUT = Path("results/bounce_inspection_002")

OUTPUT.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(VIDEO)

if not cap.isOpened():
    raise RuntimeError("Video not found")

for frame_number in range(602, 611):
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

print("Frames saved to:", OUTPUT.resolve())
