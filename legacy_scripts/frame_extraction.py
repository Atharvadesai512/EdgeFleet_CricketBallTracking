
import cv2
from pathlib import Path

video = "sample_4min.mp4"
output = Path("new_dataset/frames_10fps")
output.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(video)

if not cap.isOpened():
    raise FileNotFoundError(video)

fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0:
    raise ValueError("Invalid video FPS")

target_fps = 10
frame_number = 0
saved = 0
next_time = 0.0

while True:
    success, frame = cap.read()
    if not success:
        break

    current_time = frame_number / fps

    if current_time + 1e-9 >= next_time:
        filename = output / f"frame_{frame_number:06d}.jpg"
        if not cv2.imwrite(str(filename), frame):
            raise RuntimeError(f"Failed to save {filename}")

        saved += 1
        next_time += 1 / target_fps

    frame_number += 1

cap.release()

print("Extraction completed!")
print("Original FPS:", fps)
print("Extracted images:", saved)
print("Output folder:", output.resolve())
