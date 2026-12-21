"""Idle-only candidate training, paired evaluation and atomic promotion."""
from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

import cv2
from filelock import FileLock
import yaml

from data_prep.feedback_dataset import collect, fit_filter
from data_prep.learning_validation import blockers, detector_for, evaluate, gate
from data_prep.compare_local_candidate import score
from umpire.annotation_store import FrameReader, source_key
from umpire.learning import BASE, EXTRA, RECOVERY, ROOT, active_profile, atomic, read, revision
from umpire.live import resolve_video
from umpire.settings import UmpireSettings

SEED = Path("results/transfer_trial_01/data")


class Interrupted(Exception):
    pass


def check():
    if (ROOT/"interrupt").exists():
        raise Interrupted()


def verified_labels(source):
    """Reject suggestions and legacy records without explicit verification."""
    if source["role"] != "train":
        return []
    return [item for item in source["labels"] if item.get("weak") is False]


def training_set(settings, folder, sources):
    """Replay the fixed verified seed to avoid forgetting previous ball appearances."""
    data = folder/"data"
    for part in ("train", "val"):
        for sub in ("images", "labels"):
            shutil.copytree(SEED/sub/part, data/sub/part)
    reader = FrameReader()
    hashes = set()
    try:
        for source in sources:
            labels = verified_labels(source)
            if not labels:
                continue
            path = resolve_video(settings, source["video_id"])
            if source_key(path) != source["key"]:
                raise ValueError("Training source changed")
            for item in labels:
                check()
                frame = reader.read(path, item["frame"])
                h, w = frame.shape[:2]
                name = hashlib.sha256(frame.tobytes()).hexdigest()
                if name in hashes:
                    continue
                hashes.add(name)
                label = ""
                if item["kind"] == "ball":
                    a, b, c, d = item["box"]
                    if not (0 <= a < c <= w and 0 <= b < d <= h):
                        raise ValueError("Invalid feedback box")
                    label = f"0 {(a+c)/(2*w)} {(b+d)/(2*h)} {(c-a)/w} {(d-b)/h}\n"
                elif item["kind"] != "no_ball" or item["weak"]:
                    raise ValueError("An empty training frame must be explicitly verified")
                if not cv2.imwrite(str(data/f"images/train/{name}.jpg"), frame):
                    raise OSError("Failed to save training image")
                (data/f"labels/train/{name}.txt").write_text(label)
    finally:
        reader.close()
    config = data/"dataset.yaml"
    config.write_text(yaml.safe_dump(dict(path=data.resolve().as_posix(), names={0:"sports ball"},
                                          train="images/train", val="images/val")))
    return config


def train(settings, folder, sources):
    import torch
    from ultralytics import YOLO

    config = training_set(settings, folder, sources)
    model = YOLO(str(BASE))
    for hook in ("on_train_batch_start", "on_val_batch_start", "on_train_epoch_start"):
        model.add_callback(hook, lambda _: check())
    gpu = torch.cuda.is_available() and settings.device != "cpu"
    check()
    # Restart from the same seed and the entire current feedback snapshot,
    # so a corrected or withdrawn label never accumulates through warm starts.
    model.train(data=str(config), project=str(folder.resolve()), name="fit",
                epochs=2, batch=4, imgsz=960, workers=0, seed=17, freeze=11,
                device=settings.device if gpu else "cpu", optimizer="AdamW", lr0=.00006,
                amp="bf16" if gpu and torch.cuda.is_bf16_supported() else False,
                lrf=.15, warmup_epochs=.25, warmup_bias_lr=.0002, mosaic=0, close_mosaic=0,
                scale=.2, translate=.06, degrees=3, fliplr=.5, hsv_s=.35, hsv_v=.35,
                plots=False, verbose=False)
    shutil.copyfile(model.trainer.best, folder/"best.pt")


def detector_digest(sources):
    labels = sorted((s["key"], items) for s in sources if (items := verified_labels(s)))
    if not labels:
        return None
    return hashlib.sha256(json.dumps(["verified-v1", source_key(BASE), labels], sort_keys=True).encode()).hexdigest()


def smoke(settings, weights):
    check()
    detector = detector_for(weights, settings.device, False)
    return score(detector, SEED, "val")


def commit(folder, profile, expected_revision):
    check()
    if expected_revision != revision() or active_profile()[1]["version"] != profile["previous"]:
        raise Interrupted()
    atomic(folder/"profile.json", profile)
    if profile["passed"]:
        atomic(ROOT/"active.json", {"version":profile["version"]})


def run():
    os.environ["YOLO_OFFLINE"] = "true"
    start = revision()
    settings = UmpireSettings.load()
    check()
    data = collect(settings)
    if start != revision():
        raise Interrupted()
    atomic(ROOT/"feedback.json", data)
    old_path, current = active_profile()
    version = uuid4().hex
    folder = ROOT/version
    folder.mkdir(parents=True)
    atomic(folder/"feedback.json", data)
    sources = data["sources"]
    state = dict(candidate=version, counts=data["counts"], ratings=data["ratings"],
                 issues=data["issues"], started=time.time(), active=current["version"])

    def status(stage, **details):
        state.update(stage=stage, **details)
        atomic(ROOT/"state.json", state)

    status("fitting")
    learned = fit_filter(sources)
    atomic(folder/"bounce_filter.json", learned)
    digest = detector_digest(sources)
    changed = digest != current.get("detector_data")
    path = folder/"best.pt"
    reasons = blockers(data, current, changed)
    if not learned and not changed:
        reasons.append("Waiting for confirmed and rejected training examples")
    if not changed or not digest:
        shutil.copyfile(old_path if not changed else BASE, path)
    else:
        cache = ROOT/"detectors"/digest
        cached = read(cache/"record.json", {})
        if cached and (cache/"best.pt").is_file() and source_key(cache/"best.pt") == cached["digest"]:
            shutil.copyfile(cache/"best.pt", path)
        else:
            status("training")
            with TemporaryDirectory(dir=folder) as scratch:
                train(settings, Path(scratch), sources)
                shutil.copyfile(Path(scratch)/"best.pt", path)
            gc.collect()
            check()
            cache.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, cache/"best.pt")
            atomic(cache/"record.json", dict(digest=source_key(path)))
    check()
    if changed:
        status("checking_detector")
        previous, trial = smoke(settings, old_path), smoke(settings, path.resolve())
        status("checking_detector", detector_check={"active":previous, "candidate":trial})
        if (trial["detected"] < previous["detected"] or
                any(trial[k] > previous[k] for k in ("false_on_empty", "wrong_only", "extra_wrong")) or
                trial["median_center_error_px"] is None or
                (previous["median_center_error_px"] is not None and
                 trial["median_center_error_px"] > previous["median_center_error_px"])):
            reasons.append("Detector regressed on the fixed validation frames")
    # A detector that misses its floor must not prevent a better contact
    # filter from qualifying independently with the incumbent detector.
    if (changed and reasons and learned and learned != current["filter"]
            and not blockers(data, current, False)):
        state["detector_held"] = reasons
        reasons = []
        digest = current.get("detector_data")
        shutil.copyfile(old_path, path)
    metrics = {}
    if not reasons:
        status("validating")
        before = evaluate(settings, data, old_path, current["filter"], check)
        after = evaluate(settings, data, path.resolve(), learned, check)
        reasons.extend(gate(before, after))
        metrics = dict(active=before, candidate=after)
    profile = dict(version=version, previous=current["version"], revision=start, filter=learned,
                   detector_held=state.get("detector_held", []),
                   detector_data=digest, digest=source_key(path), base=source_key(BASE),
                   specialist=source_key(EXTRA), recovery=source_key(RECOVERY),
                   training_groups=sorted(set(current.get("training_groups", [])) |
                                          {s["group"] for s in sources if s["role"]=="train"}),
                   training_keys=sorted(set(current.get("training_keys", [])) |
                                        {s["key"] for s in sources if s["role"]=="train"}),
                   validation_groups=sorted({s["group"] for s in sources if s["role"]=="val"}),
                   metrics=metrics, passed=not reasons, reasons=reasons, finished=time.time())
    commit(folder, profile, start)
    status("held" if reasons else "promoted", revision=start, reasons=reasons, fitted=learned is not None,
           active=current["version"] if reasons else version, finished=profile["finished"])


def process_pending():
    """Only one Studio worker may fit or promote from a feedback revision."""
    ROOT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(ROOT/"training.lock")):
        # A second monitor may have queued the same work while the first
        # was validating. Recheck after acquiring the cross-process lock.
        if read(ROOT/"state.json", {}).get("revision") != revision():
            run()


if __name__ == "__main__":
    try:
        process_pending()
    except Interrupted:
        print("Paused for foreground work or revised feedback.")
        raise SystemExit(75)
