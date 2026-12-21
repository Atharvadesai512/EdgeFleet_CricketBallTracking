
import cv2
import csv
from pathlib import Path

VIDEO = "sample_4min.mp4"
OUTPUT = Path("new_dataset/delivery_windows.csv")
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(VIDEO)
if not cap.isOpened():
    raise FileNotFoundError(VIDEO)

fps = cap.get(cv2.CAP_PROP_FPS)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

deliveries = []
start_frame = None
paused = False
frame_number = 0

print("SPACE = Pause/Play")
print("S = Start delivery")
print("E = End delivery")
print("A / D = Move backward/forward 1 second")
print("Q = Save and quit")

while frame_number < total:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ok, frame = cap.read()
    if not ok:
        break

    display = cv2.resize(frame, (960, 540))
    timestamp = frame_number / fps

    cv2.putText(
        display,
        f"Time: {timestamp:.1f}s | Deliveries: {len(deliveries)}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    if start_frame is not None:
        cv2.putText(
            display, "DELIVERY STARTED",
            (20, 75), cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 0), 2
        )

    cv2.imshow("Mark Cricket Deliveries", display)

    key = cv2.waitKey(0 if paused else max(1, int(1000 / fps))) & 0xFF

    if key == ord("q"):
        break
    elif key == 32:
        paused = not paused
    elif key == ord("s"):
        start_frame = frame_number
        print(f"Start: {timestamp:.2f}s")
    elif key == ord("e"):
        if start_frame is not None and frame_number > start_frame:
            deliveries.append([
                len(deliveries) + 1,
                start_frame,
                frame_number,
                round(start_frame / fps, 3),
                round(frame_number / fps, 3)
            ])
            print(f"Saved delivery {len(deliveries)}")
            start_frame = None
    elif key == ord("a"):
        frame_number = max(0, frame_number - round(fps))
        paused = True
        continue
    elif key == ord("d"):
        frame_number = min(total - 1, frame_number + round(fps))
        paused = True
        continue

    if not paused:
        frame_number += 1

cap.release()
cv2.destroyAllWindows()

with open(OUTPUT, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "delivery_id", "start_frame", "end_frame",
        "start_seconds", "end_seconds"
    ])
    writer.writerows(deliveries)

print(f"\nSaved {len(deliveries)} deliveries to {OUTPUT}")
