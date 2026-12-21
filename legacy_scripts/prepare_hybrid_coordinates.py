
import pandas as pd
from pathlib import Path

# Project paths
INPUT_FILE = Path("results/hybrid_detection/hybrid_ball_detections.csv")
OUTPUT_FILE = Path("results/hybrid_detection/hybrid_coordinates_verified.csv")

# Video FPS
FPS = 24.0

def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "delivery_id",
        "frame",
        "x",
        "y",
        "status",
        "yolo_confidence"
    ]

    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Keep only direct YOLO detections
    clean = df[df["status"] == "YOLO_DETECTED"].copy()

    # Remove rows without usable coordinates or confidence
    clean = clean.dropna(
        subset=["delivery_id", "frame", "x", "y", "yolo_confidence"]
    )

    # Standardize numeric columns
    for col in ["frame", "x", "y", "yolo_confidence"]:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")

    clean = clean.dropna(
        subset=["frame", "x", "y", "yolo_confidence"]
    )

    # Calculate timestamp using video FPS
    clean["time_sec"] = clean["frame"] / FPS

    # Rename confidence column for compatibility with bounce detector
    clean = clean.rename(
        columns={"yolo_confidence": "confidence"}
    )

    # Keep a consistent column order
    clean = clean[
        [
            "delivery_id",
            "frame",
            "time_sec",
            "x",
            "y",
            "confidence",
            "status"
        ]
    ]

    clean = clean.sort_values(
        ["delivery_id", "frame"]
    ).reset_index(drop=True)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(OUTPUT_FILE, index=False)

    print("\nHYBRID COORDINATE DATASET CREATED")
    print("--------------------------------")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Total direct YOLO detections: {len(clean)}")
    print(f"Deliveries represented: {clean['delivery_id'].nunique()}")
    print(f"Video FPS used: {FPS}")

    print("\nFirst 10 rows:")
    print(clean.head(10).to_string(index=False))

if __name__ == "__main__":
    main()
