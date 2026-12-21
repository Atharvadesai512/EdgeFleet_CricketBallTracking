
import cv2
import csv
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# -------- SETTINGS --------
MODEL_PATH = "models/best_640.pt"
VIDEO_PATH = "sample_4min.mp4"
WINDOWS_PATH = "new_dataset/delivery_windows.csv"

OUTPUT_DIR = Path("results/kalman_tracking")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIDENCE = 0.15
MAX_MISSING = 5
MAX_DISTANCE = 90

model = YOLO(MODEL_PATH)

# -------- KALMAN FILTER --------
def create_kalman():
    kf = cv2.KalmanFilter(4, 2)

    # State: x, y, velocity_x, velocity_y
    kf.transitionMatrix = np.array([
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ], dtype=np.float32)

    kf.measurementMatrix = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0]
    ], dtype=np.float32)

    kf.processNoiseCov = np.eye(4, dtype=np.float32) * 2
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 10
    kf.errorCovPost = np.eye(4, dtype=np.float32) * 100

    return kf


# -------- LOAD DELIVERY WINDOWS --------
with open(WINDOWS_PATH, newline="") as f:
    windows = list(csv.DictReader(f))

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("Could not open video")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

all_rows = []

for delivery in windows:

    delivery_id = int(delivery["delivery_id"])
    start = int(delivery["start_frame"])
    end = int(delivery["end_frame"])

    print(f"Processing delivery {delivery_id}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    writer = cv2.VideoWriter(
        str(OUTPUT_DIR / f"delivery_{delivery_id:03d}.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    kalman = create_kalman()
    initialized = False
    missing = 0
    trail = []

    for frame_number in range(start, end + 1):

        success, frame = cap.read()
        if not success:
            break

        prediction = model.predict(
            frame,
            imgsz=640,
            conf=CONFIDENCE,
            verbose=False
        )[0]

        detections = []

        for box in prediction.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0])

            x = (x1 + x2) / 2
            y = (y1 + y2) / 2

            detections.append((x, y, conf))

        position = None
        status = "NO_DETECTION"

        if not initialized:
            if detections:
                # Initial detection: highest confidence
                x, y, conf = max(
                    detections, key=lambda d: d[2]
                )

                kalman.statePost = np.array(
                    [[x], [y], [0], [0]],
                    dtype=np.float32
                )

                kalman.statePre = kalman.statePost.copy()

                initialized = True
                position = (x, y)
                status = "DETECTED"
                missing = 0

        else:
            predicted = kalman.predict()

            px = float(predicted[0, 0])
            py = float(predicted[1, 0])

            nearby = [
                d for d in detections
                if np.hypot(d[0] - px, d[1] - py)
                <= MAX_DISTANCE
            ]

            if nearby:
                x, y, conf = min(
                    nearby,
                    key=lambda d: np.hypot(
                        d[0] - px, d[1] - py
                    )
                )

                measurement = np.array(
                    [[x], [y]],
                    dtype=np.float32
                )

                kalman.correct(measurement)

                position = (x, y)
                status = "DETECTED"
                missing = 0

            else:
                missing += 1

                if missing <= MAX_MISSING:
                    position = (px, py)
                    status = "PREDICTED"
                else:
                    initialized = False
                    trail = []

        if position is not None:
            x, y = position
            trail.append((int(x), int(y)))

            if len(trail) > 30:
                trail.pop(0)

            color = (
                (0, 255, 0)
                if status == "DETECTED"
                else (0, 255, 255)
            )

            cv2.circle(
                frame, (int(x), int(y)),
                8, color, 2
            )

            for i in range(1, len(trail)):
                cv2.line(
                    frame,
                    trail[i - 1],
                    trail[i],
                    (255, 0, 0),
                    2
                )

        cv2.putText(
            frame,
            f"Delivery {delivery_id} | {status}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        all_rows.append({
            "delivery_id": delivery_id,
            "frame": frame_number,
            "time_sec": round(frame_number / fps, 3),
            "x": round(float(position[0]), 2)
                 if position else "",
            "y": round(float(position[1]), 2)
                 if position else "",
            "status": status
        })

        writer.write(frame)

    writer.release()

cap.release()

csv_path = OUTPUT_DIR / "ball_trajectories.csv"

with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "delivery_id", "frame", "time_sec",
            "x", "y", "status"
        ]
    )
    writer.writeheader()
    writer.writerows(all_rows)

print("\nTracking completed!")
print("Saved videos to:", OUTPUT_DIR)
print("Saved trajectories to:", csv_path)
