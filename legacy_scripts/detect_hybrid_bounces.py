
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent

COORDINATES = (
    BASE / "results" / "hybrid_detection"
    / "hybrid_coordinates_verified.csv"
)

OUTPUT = (
    BASE / "results" / "hybrid_detection"
    / "hybrid_bounce_candidates.csv"
)

# Initial experimental settings
MIN_CONFIDENCE = 0.10
MIN_POINTS = 5
SMOOTH_WINDOW = 3
MIN_DIRECTION_CHANGE = 2.0
MAX_FRAME_GAP = 5

if not COORDINATES.exists():
    raise FileNotFoundError(COORDINATES)

df = pd.read_csv(COORDINATES)

required = {
    "delivery_id", "frame", "time_sec",
    "x", "y", "confidence"
}

missing = required - set(df.columns)

if missing:
    raise ValueError(f"Missing CSV columns: {missing}")

results = []

for delivery_id, delivery in df.groupby("delivery_id"):

    points = delivery.copy()

    points = points[
        points["confidence"] >= MIN_CONFIDENCE
    ]

    points = (
        points.sort_values("confidence", ascending=False)
        .drop_duplicates("frame")
        .sort_values("frame")
        .reset_index(drop=True)
    )

    if len(points) < MIN_POINTS:
        results.append({
            "delivery_id": delivery_id,
            "frame": None,
            "time_sec": None,
            "x": None,
            "y": None,
            "detected_points": len(points),
            "direction_change": None,
            "status": "INSUFFICIENT_DATA"
        })
        continue

    # Smooth vertical ball coordinates
    points["smooth_y"] = (
        points["y"]
        .rolling(
            window=SMOOTH_WINDOW,
            center=True,
            min_periods=1
        )
        .median()
    )

    frames = points["frame"].to_numpy(dtype=float)
    y = points["smooth_y"].to_numpy(dtype=float)

    candidates = []

    for i in range(2, len(points) - 2):

        before_dt = frames[i] - frames[i - 2]
        after_dt = frames[i + 2] - frames[i]

        if before_dt <= 0 or after_dt <= 0:
            continue

        if before_dt > MAX_FRAME_GAP or after_dt > MAX_FRAME_GAP:
            continue

        before_velocity = (
            y[i] - y[i - 2]
        ) / before_dt

        after_velocity = (
            y[i + 2] - y[i]
        ) / after_dt

        # Descending followed by ascending
        if (
            before_velocity > MIN_DIRECTION_CHANGE
            and after_velocity < -MIN_DIRECTION_CHANGE
        ):
            score = before_velocity - after_velocity
            candidates.append((score, i))

    if not candidates:
        results.append({
            "delivery_id": delivery_id,
            "frame": None,
            "time_sec": None,
            "x": None,
            "y": None,
            "detected_points": len(points),
            "direction_change": None,
            "status": "NO_CANDIDATE"
        })
        continue

    score, index = max(candidates)
    point = points.iloc[index]

    results.append({
        "delivery_id": delivery_id,
        "frame": int(point["frame"]),
        "time_sec": round(float(point["time_sec"]), 3),
        "x": round(float(point["x"]), 2),
        "y": round(float(point["y"]), 2),
        "detected_points": len(points),
        "direction_change": round(float(score), 3),
        "status": "REVIEW_REQUIRED"
    })

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

result_df = pd.DataFrame(results)
result_df.to_csv(OUTPUT, index=False)

print("\n===== HYBRID BOUNCE CANDIDATES =====")
print(result_df.to_string(index=False))

print("\n===== STATUS SUMMARY =====")
print(result_df["status"].value_counts().to_string())

print("\nSaved to:", OUTPUT)
print("\nAll detected candidates require visual verification.")
