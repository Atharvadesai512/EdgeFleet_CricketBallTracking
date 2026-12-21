"""Evaluate frozen v2, v4 and v5 on the same v5 holdout and delivery windows."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from eval_delivery_models import Detectors, MODEL_V2, ROOT, UmpireSettings, cases, replay

DATA = ROOT / "new_dataset/yolo_ball_dataset_v5"
RUN = ROOT / "results/ball_training/ball_v5_verified"
WEIGHTS = {
    "v2": MODEL_V2,
    "v4": ROOT / "results/ball_training/ball_v4_real_data/weights/best.pt",
    "v5": RUN / "weights/best.pt",
}


def csv_write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def box_metrics(rows):
    hits = [r for r in rows if r["matched"]]
    misses = len(rows) - len(hits)
    false_boxes = sum(r["boxes"] for r in rows) - len(hits)
    return dict(images=len(rows), matches=len(hits), misses=misses, unmatched_boxes=false_boxes,
                mean_matched_error_px=round(float(np.mean([r["error_px"] for r in hits])), 2) if hits else None)


def main():
    for weights in WEIGHTS.values():
        if not weights.is_file():
            raise FileNotFoundError(weights)
    with (DATA / "split_manifest.csv").open(encoding="utf-8-sig") as file:
        all_rows = list(csv.DictReader(file))
    held = [r for r in all_rows if r["split"] == "test"]
    gallery = RUN / "evidence"
    gallery.mkdir(exist_ok=True)
    training = cv2.imread(str(RUN / "train_batch0.jpg"))
    if training is not None:
        cv2.imwrite(str(gallery / "training_samples.jpg"), training)
    detectors, metrics = {}, []
    settings = UmpireSettings.load()
    for key, weights in WEIGHTS.items():
        detector = Detectors(str(weights), "", 1280, .15, with_person=False)
        detectors[key] = detector
        result = detector.ball._model.val(data=str(DATA / "data.yaml"), split="test", imgsz=1280,
                                          conf=.001, device=0, workers=0, plots=False, verbose=False,
                                          project=str(RUN), name=f"validation_{key}")
        metrics.append(dict(model=key, precision=float(result.box.mp), recall=float(result.box.mr),
                            map50=float(result.box.map50), map50_95=float(result.box.map),
                            inference_ms=float(result.speed["inference"])))
    observations = []
    index = ["# V5 visual evaluation", "",
             "[Training samples](training_samples.jpg)", "",
             "[Detector metrics](../detector_metrics.csv) · [Delivery metrics](../delivery_summary.json)",
             "", "Green shows the audited ball box. Yellow shows model proposals at confidence 0.15.",
             "A center is matched if it lies within 22 source pixels of the annotated center.", ""]
    training_preview = [r for r in all_rows if r["split"] == "train" and "005659022" in r["video"]]
    for row in held + training_preview:
        is_test = row["split"] == "test"
        image_path = Path(row["image"])
        frame = cv2.imread(str(image_path))
        h, w = frame.shape[:2]
        _, x, y, bw, bh = map(float, (DATA / "labels" / row["split"] / image_path.with_suffix(".txt").name).read_text().split())
        truth = np.array([x * w, y * h])
        true_box = ((round((x - bw / 2) * w), round((y - bh / 2) * h)),
                    (round((x + bw / 2) * w), round((y + bh / 2) * h)))
        cx, cy = map(round, truth)
        crop = np.s_[max(0, cy - 90):cy + 90, max(0, cx - 130):cx + 130]
        panels = []
        for key, detector in detectors.items():
            boxes = detector.ball_detections(frame)
            distances = [float(np.linalg.norm(b.center - truth)) for b in boxes]
            error = min(distances, default=None)
            matched = error is not None and error <= 22
            if is_test:
                observations.append(dict(model=key, video=row["video"], delivery=row["delivery"], frame=row["frame"],
                                     stage="contact" if row["provenance"] == "prior" else "flight",
                                     small=min(bw * w, bh * h) <= 20, boxes=len(boxes), matched=matched,
                                     error_px=round(error, 2) if error is not None else None))
            drawn = frame.copy()
            cv2.rectangle(drawn, *true_box, (50, 255, 30), 2)
            for box in boxes:
                xa, ya, xb, yb = map(round, box.box)
                cv2.rectangle(drawn, (xa, ya), (xb, yb), (0, 230, 255), 2)
                cv2.putText(drawn, f"{box.conf:.2f}", (xa, max(15, ya - 5)), 0, .55, (0, 230, 255), 1)
            overview = cv2.resize(drawn, (360, 203))
            zoom = cv2.resize(drawn[crop], (360, 248))
            panel = cv2.copyMakeBorder(np.vstack([overview, zoom]), 0, 30, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(panel, f"{key} | {'match' if matched else 'miss'} | {len(boxes)} boxes",
                        (6, 472), 0, .52, (255, 255, 255), 1, cv2.LINE_AA)
            panels.append(panel)
        filename = f"boxes_{image_path.stem}.jpg"
        cv2.imwrite(str(gallery / filename), np.hstack(panels))
        index.append(f"- [{row['video']} · frame {row['frame']} · "
                     f"{'test' if is_test else 'training preview, unscored'}]({filename})")
    csv_write(RUN / "detector_metrics.csv", metrics)
    csv_write(RUN / "detector_frame_audit.csv", observations)
    breakdown = {}
    for key in WEIGHTS:
        subset = [r for r in observations if r["model"] == key]
        breakdown[key] = {"overall": box_metrics(subset)}
        for field in ("video", "stage", "small"):
            breakdown[key][field] = {str(value): box_metrics([r for r in subset if r[field] == value])
                                     for value in sorted({r[field] for r in subset})}
    (RUN / "detector_breakdown.json").write_text(json.dumps(breakdown, indent=2), encoding="utf-8")

    index.extend(["", "## End-to-end delivery evidence", ""])
    rows = []
    for key, weights in WEIGHTS.items():
        detector = Detectors(str(weights), "", settings.ball_imgsz, settings.ball_conf, with_person=False)
        for case in cases():
            result = replay(detector, settings, case, gallery, key, detector_first=True)
            rows.append(result)
            print(result, flush=True)
            index.append(f"- [{key} · {result['video']} · {result['truth_frame']} · {result['verdict']}]"
                         f"({Path(result['video']).stem}_{result['truth_frame']}_{key}.jpg)")
    csv_write(RUN / "delivery_comparison.csv", rows)
    summary = {}
    for key in WEIGHTS:
        summary[key] = {}
        for group in sorted({r["group"] for r in rows}):
            subset = [r for r in rows if r["model"] == key and r["group"] == group]
            pairs = [(r["truth_side"].replace("-", "_"), r["verdict"]) for r in subset]
            binary = [(a, b) for a, b in pairs if a in {"LEGAL", "NO_BALL"}]
            fits = [r for r in subset if r["error_px"] is not None]
            summary[key][group] = dict(
                cases=len(subset), binary_references=len(binary), binary_correct=sum(a == b for a, b in binary),
                review=sum(b == "REVIEW" for _, b in pairs), fits_within_one_frame=sum(abs(r["error_frames"]) <= 1 for r in fits),
                mean_fit_error_px=round(float(np.mean([r["error_px"] for r in fits])), 2) if fits else None,
                missed_no_ball=sum(a == "NO_BALL" and b != a for a, b in binary),
                false_no_ball=sum(a == "LEGAL" and b == "NO_BALL" for a, b in binary),
                false_legal=sum(a == "NO_BALL" and b == "LEGAL" for a, b in binary))
    (RUN / "delivery_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (gallery / "index.md").write_text("\n".join(index) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
