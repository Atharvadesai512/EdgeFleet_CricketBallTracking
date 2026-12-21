
from pathlib import Path
import csv
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "ball_v2_best.pt"
IMAGE_DIR = ROOT / "new_dataset/yolo_ball_dataset/images/val"
LABEL_DIR = ROOT / "new_dataset/yolo_ball_dataset/labels/val"
OUTPUT = ROOT / "results/ball_error_analysis/detailed_errors.csv"

model = YOLO(str(MODEL))
rows = []

for image in sorted(IMAGE_DIR.iterdir()):
    if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue

    label = LABEL_DIR / f"{image.stem}.txt"

    gt = []
    if label.exists():
        for line in label.read_text().splitlines():
            parts = line.split()
            if len(parts) == 5:
                _, x, y, w, h = map(float, parts)
                gt.append([x, y, w, h])

    result = model.predict(
        str(image), imgsz=960, conf=0.15,
        iou=0.7, device=0, verbose=False
    )[0]

    pred = result.boxes.xywhn.cpu().tolist()
    pred_conf = result.boxes.conf.cpu().tolist()

    matched = set()
    tp = 0

    for p in pred:
        best_iou = 0
        best_idx = -1

        for i, g in enumerate(gt):
            if i in matched:
                continue

            px, py, pw, ph = p
            gx, gy, gw, gh = g

            ix1 = max(px-pw/2, gx-gw/2)
            iy1 = max(py-ph/2, gy-gh/2)
            ix2 = min(px+pw/2, gx+gw/2)
            iy2 = min(py+ph/2, gy+gh/2)

            inter = max(0, ix2-ix1) * max(0, iy2-iy1)
            union = pw*ph + gw*gh - inter
            score = inter/union if union else 0

            if score > best_iou:
                best_iou, best_idx = score, i

        if best_iou >= 0.5:
            tp += 1
            matched.add(best_idx)

    fp = len(pred) - tp
    fn = len(gt) - tp

    rows.append({
        "image": image.name,
        "ground_truth": len(gt),
        "predictions": len(pred),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "confidence_scores": ";".join(
            f"{c:.3f}" for c in pred_conf
        )
    })

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("Images analysed:", len(rows))
print("Ground-truth balls:", sum(r["ground_truth"] for r in rows))
print("True positives:", sum(r["true_positives"] for r in rows))
print("False positives:", sum(r["false_positives"] for r in rows))
print("False negatives:", sum(r["false_negatives"] for r in rows))
print("Detailed report:", OUTPUT)
