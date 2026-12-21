"""Compare ball_v4 with its baseline on the locked image splits.

Does nothing unless you pass --approve. Does not open a test or reserved video
and does not change thresholds from the existing 960px validation setup.
"""

from __future__ import annotations

import argparse
import csv
import sys

from ultralytics import YOLO

from batch02_common import (
    GUARDED_KEYS,
    MODEL_V2,
    ORIGINAL_DATASET,
    ROOT,
    V4_DATASET,
    assert_no_test_contamination,
    spec,
)

PROJECT = ROOT / "results" / "ball_training"
RUN_NAME = "ball_v4_real_data"
V4_WEIGHTS = PROJECT / RUN_NAME / "weights" / "best.pt"


def _evaluate(model, data_yaml, split: str) -> dict:
    metrics = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=960,
        conf=0.15,
        iou=0.7,
        device=0,
        workers=0,
        plots=False,
        verbose=False,
    )
    speed = getattr(metrics, "speed", {}) or {}
    return {
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "map50": round(float(metrics.box.map50), 4),
        "map50_95": round(float(metrics.box.map), 4),
        "inference_ms": round(float(speed.get("inference", 0.0)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ball v4 after explicit approval")
    parser.add_argument("--approve", action="store_true")
    args = parser.parse_args()

    jobs = [
        ("existing_val_37", ORIGINAL_DATASET / "data.yaml", "val"),
        ("existing_test_58", ORIGINAL_DATASET / "data.yaml", "test"),
        ("v4_val_old_plus_new", V4_DATASET / "data.yaml", "val"),
        ("new_delivery_val", V4_DATASET / "new_val.yaml", "val"),
    ]
    print("Evaluation plan")
    print(f"Baseline: {MODEL_V2}")
    print(f"Candidate: {V4_WEIGHTS}")
    print("imgsz 960, conf 0.15, iou 0.7, device 0")
    print("Never read:", ", ".join(spec(key).filename for key in GUARDED_KEYS))
    for name, data_yaml, split in jobs:
        print(f"- {name}: {data_yaml.name} split={split}")

    if not args.approve:
        print("\nEvaluation was not started. Approve it with:")
        print("python data_prep/eval_ball_v4.py --approve")
        sys.exit(0)

    if not V4_WEIGHTS.is_file():
        raise FileNotFoundError(f"Missing trained weights: {V4_WEIGHTS}")
    for _, data_yaml, _ in jobs:
        if not data_yaml.is_file():
            raise FileNotFoundError(data_yaml)
        assert_no_test_contamination(data_yaml.read_text(encoding="utf-8"), str(data_yaml))

    models = {
        "ball_v2_best": YOLO(str(MODEL_V2)),
        "ball_v4_real_data": YOLO(str(V4_WEIGHTS)),
    }
    rows = []
    for model_name, model in models.items():
        for job_name, data_yaml, split in jobs:
            if job_name == "new_delivery_val":
                val_dir = V4_DATASET / "images" / "new_val"
                if not val_dir.is_dir() or not any(val_dir.glob("*")):
                    print("Skipping new delivery validation: that group was not created.")
                    continue
            scores = _evaluate(model, data_yaml, split)
            rows.append({"model": model_name, "set": job_name, **scores})
            print(
                f"{model_name} {job_name}: "
                f"P {scores['precision']}  R {scores['recall']}  "
                f"mAP50 {scores['map50']}  mAP50-95 {scores['map50_95']}  "
                f"inference {scores['inference_ms']} ms"
            )

    output = PROJECT / RUN_NAME / "comparison.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("Saved:", output)


if __name__ == "__main__":
    main()
