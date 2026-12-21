"""Draft ball boxes for extracted frames using ball_v2_best.pt.

Predictions are review aids. They are not ground truth and they are never
copied into the training dataset. Frames with no box are listed for review;
they are not labeled as empty negatives.

    python data_prep/batch02_draft_labels.py --video turf
"""

from __future__ import annotations

import argparse
import csv

import torch
from ultralytics import YOLO

from batch02_common import (
    DRAFT_CONF,
    MODEL_V2,
    VIDEOS,
    draft_predictions_path,
    draft_root,
    list_extracted_frames,
    no_detection_path,
    require_train,
    spec,
    write_yolo_boxes,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Draft ball boxes for review")
    parser.add_argument("--video", required=True, choices=sorted(VIDEOS))
    args = parser.parse_args()
    key = args.video
    require_train(key)
    if not MODEL_V2.is_file():
        raise FileNotFoundError(MODEL_V2)
    frames = list_extracted_frames(key)
    if not frames:
        raise RuntimeError(
            "No extracted frames. Mark deliveries, then run "
            f"python data_prep/batch02_extract_frames.py --video {key}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected. Draft labeling stopped.")

    print(f"Video: {spec(key).filename}")
    print(f"Checkpoint: {MODEL_V2}")
    print(f"Frames: {len(frames)}")
    print(f"Draft confidence: {DRAFT_CONF}")
    print("These boxes are drafts. Review every frame before training.")

    model = YOLO(str(MODEL_V2))
    prediction_rows = []
    no_detection = []

    for frame in frames:
        result = model.predict(
            source=str(frame["image"]),
            imgsz=960,
            conf=DRAFT_CONF,
            iou=0.5,
            device=0,
            verbose=False,
        )[0]
        boxes = []
        if result.boxes is not None and len(result.boxes):
            xywhn = result.boxes.xywhn.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()
            for (xc, yc, bw, bh), conf, cls_id in zip(xywhn, confs, classes):
                if int(cls_id) != 0:
                    continue
                xc = min(1.0, max(0.0, float(xc)))
                yc = min(1.0, max(0.0, float(yc)))
                bw = min(1.0, max(0.0, float(bw)))
                bh = min(1.0, max(0.0, float(bh)))
                if bw <= 0 or bh <= 0:
                    continue
                boxes.append((xc, yc, bw, bh))
                prediction_rows.append(
                    {
                        "delivery_id": frame["delivery_id"],
                        "frame": frame["frame"],
                        "image": frame["image"].name,
                        "class_id": 0,
                        "confidence": round(float(conf), 4),
                        "x_center": round(xc, 6),
                        "y_center": round(yc, 6),
                        "width": round(bw, 6),
                        "height": round(bh, 6),
                    }
                )
        if len(boxes) > 1:
            # Ambiguous frame: keep only the most confident box for the reviewer.
            best = max(range(len(boxes)), key=lambda i: [row["confidence"] for row in prediction_rows[-len(boxes):]][i])
            boxes = [boxes[best]]
        if boxes:
            write_yolo_boxes(frame["draft"], boxes)
        elif frame["draft"].exists():
            frame["draft"].unlink()
        if not boxes:
            no_detection.append(
                {
                    "delivery_id": frame["delivery_id"],
                    "frame": frame["frame"],
                    "image": frame["image"].name,
                }
            )

    pred_path = draft_predictions_path(key)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    with pred_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "delivery_id",
                "frame",
                "image",
                "class_id",
                "confidence",
                "x_center",
                "y_center",
                "width",
                "height",
            ],
        )
        writer.writeheader()
        writer.writerows(prediction_rows)

    empty_path = no_detection_path(key)
    with empty_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["delivery_id", "frame", "image"])
        writer.writeheader()
        writer.writerows(no_detection)

    print("\nDraft labeling finished")
    print("Boxes written:", len(prediction_rows))
    print("Frames with no detection:", len(no_detection))
    print("Confidence file:", pred_path)
    print("YOLO drafts:", draft_root(key))
    print(f"Next: python data_prep/batch02_review_labels.py --video {key}")


if __name__ == "__main__":
    main()
