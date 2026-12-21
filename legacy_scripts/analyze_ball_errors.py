
from ultralytics import YOLO
from pathlib import Path
import csv

MODEL = "models/ball_v2_best.pt"
DATA = "new_dataset/yolo_ball_dataset/data.yaml"

model = YOLO(MODEL)

# Evaluate at a fixed confidence threshold
metrics = model.val(
    data=DATA,
    split="val",
    imgsz=960,
    conf=0.15,
    iou=0.7,
    device=0,
    workers = 0,
    plots=True,
    save_json=False
)

print("\nVALIDATION SUMMARY")
print("Precision:", round(metrics.box.mp, 4))
print("Recall:", round(metrics.box.mr, 4))
print("mAP50:", round(metrics.box.map50, 4))
print("mAP50-95:", round(metrics.box.map, 4))

# Save detailed per-image prediction counts
images = Path("new_dataset/yolo_ball_dataset/images/val")
output = Path("results/ball_error_analysis")
output.mkdir(parents=True, exist_ok=True)

rows = []

for image in sorted(images.glob("*")):
    if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue

    result = model.predict(
        source=str(image),
        imgsz=960,
        conf=0.15,
        iou=0.7,
        device=0,
        verbose=False
    )[0]

    rows.append({
        "image": image.name,
        "predicted_balls": len(result.boxes),
        "max_confidence": (
            round(float(result.boxes.conf.max()), 4)
            if len(result.boxes) else 0
        )
    })

with open(output / "prediction_counts.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\nReport saved to:", output.resolve())
print("Images analysed:", len(rows))
print("Images with no detections:",
      sum(r["predicted_balls"] == 0 for r in rows))
print("Images with multiple detections:",
      sum(r["predicted_balls"] > 1 for r in rows))
