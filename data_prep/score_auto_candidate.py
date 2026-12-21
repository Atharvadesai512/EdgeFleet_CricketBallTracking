"""Choose a checkpoint on human validation labels at Studio's fixed operating point."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import cv2
import numpy as np

from data_prep.auto_labels import detector, overlap
from umpire.annotation_store import source_key
from umpire.ball_appearance import rejection_reason
from umpire.ball_tracking import tracking_detector
from umpire.detector import FullFrameFallback
from umpire.learning import BASE, EXTRA, atomic, read


def labeled(data, split):
    samples = []
    for path in sorted((data / "images" / split).glob("*.jpg")):
        image = cv2.imread(str(path))
        truth = (data / "labels" / split / (path.stem + ".txt")).read_text().split()
        box = None
        if truth:
            cls, x, y, w, h = map(float, truth)
            if cls != 0:
                raise ValueError("Single ball class required")
            b = np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
            box = b * np.array([image.shape[1], image.shape[0]] * 2)
        samples.append((path.stem, image, box))
    if not samples:
        raise ValueError("No validation images")
    return samples


def metrics(items):
    frames = len(items)
    positive = sum(i["positive"] for i in items)
    tp = sum(i["hit"] for i in items)
    count = sum(i["predictions"] for i in items)
    fp = count - tp
    fn = positive - tp
    errors = [i["error_px"] for i in items if i["hit"]]
    return {
        "frames": frames,
        "positive": positive,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "empty_with_box": sum(not i["positive"] and i["predictions"] > 0 for i in items),
        "precision": round(tp / max(count, 1), 5),
        "recall": round(tp / max(positive, 1), 5),
        "f1": round(2 * tp / max(count + positive, 1), 5),
        "iou50_hits": sum(i["iou"] >= 0.5 for i in items),
        "median_error_px": round(float(np.median(errors)), 3) if errors else None,
    }


def measure(model, samples):
    results = []
    for name, im, box in samples:
        boxes = [b for b in model.detect(im) if not rejection_reason(im, b, "any")]
        errors = []
        iou = 0.0
        if box is not None:
            center = (box[:2] + box[2:]) / 2
            for d in boxes:
                if np.all(abs(d.center - center) <= (box[2:] - box[:2]) / 2 + 4):
                    errors.append(float(np.linalg.norm(d.center - center)))
                iou = max(iou, overlap(d.box, box))
        results.append(
            {
                "name": name,
                "positive": box is not None,
                "hit": bool(errors),
                "predictions": len(boxes),
                "iou": iou,
                "error_px": min(errors, default=None),
            }
        )
    report = {"overall": metrics(results)}
    for name, manual in [("dashboard", True), ("legacy", False)]:
        part = [s for s in results if s["name"].startswith("human_") == manual]
        if part:
            report[name] = metrics(part)
    return report


def paired(weights, samples):
    primary = detector(weights)
    extra = detector(EXTRA, 0.2)
    return {
        "primary": measure(primary, samples),
        "recorded": measure(FullFrameFallback(primary, extra), samples),
    }


def rank(scores, baseline):
    # Prefer checkpoints preserving precision and recall for both the
    # primary pass and the recorded fallback. Never choose on test frames.
    ds = []
    for mode in ("primary", "recorded"):
        for scope in ("overall", "dashboard", "legacy"):
            p, q = scores[mode][scope], baseline[mode][scope]
            ds.extend(p[k] - q[k] for k in ("precision", "recall"))
    a, b = (scores[t]["overall"] for t in ("primary", "recorded"))
    return (
        min(ds) >= 0,
        min(ds),
        a["f1"] + b["f1"],
        a["iou50_hits"] + b["iou50_hits"],
        -(a["median_error_px"] or 1000),
    )


def select(root):
    from ultralytics.utils.torch_utils import strip_optimizer

    folder = root / "run/weights"
    samples = labeled(root / "data", "val")
    report = {"baseline": paired(BASE, samples)}
    paths = sorted(folder.glob("epoch*.pt"), key=lambda p: int(p.stem[5:])) + [folder / "best.pt"]
    for path in paths:
        info = read(path.with_suffix(".training.json"))
        if (
            source_key(path) != info["checkpoint_sha256"]
            or source_key(BASE) != info["starting_checkpoint_sha256"]
        ):
            raise ValueError("Training lineage does not match")
        report[path.name] = paired(path, samples)
        print(
            path.name,
            [
                (v["overall"]["tp"], v["overall"]["fp"], v["overall"]["f1"])
                for v in report[path.name].values()
            ],
            flush=True,
        )
        atomic(root / "validation.json", report)
        tracking_detector.cache_clear()
        gc.collect()
    winner = max(paths, key=lambda p: rank(report[p.name], report["baseline"]))
    dest = root / "selected.pt"
    if dest.exists():
        raise FileExistsError(dest)
    strip_optimizer(str(winner), str(dest))
    info = read(winner.with_suffix(".training.json"))
    info.update(
        chosen_from=winner.name,
        checkpoint_sha256=source_key(dest),
        validation=report[winner.name],
        selection_basis="Human validation only, before test scoring",
    )
    atomic(dest.with_suffix(".training.json"), info)
    print("Selected", winner.name, flush=True)


def held_test(root):
    samples = labeled(root / "data", "test")
    path = root / "selected.pt"
    meta = read(path.with_suffix(".training.json"))
    if source_key(path) != meta["checkpoint_sha256"]:
        raise ValueError("Changed candidate")
    result = {k: paired(w, samples) for k, w in (("baseline", BASE), ("candidate", path))}
    print(
        "Held recording score",
        [(k, v["primary"]["overall"], v["recorded"]["overall"]) for k, v in result.items()],
    )
    atomic(root / "reserved.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", type=Path)
    p.add_argument("--held-test", action="store_true")
    args = p.parse_args()
    (held_test if args.held_test else select)(args.experiment)
