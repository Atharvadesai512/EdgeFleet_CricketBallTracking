"""Frame labels, resumable cursors, and isolated training snapshots."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import shutil
from threading import RLock
from uuid import uuid4

import cv2
import numpy as np
from .dataset_split import held_out_groups, load_plan, split_planned, source_role


@lru_cache(maxsize=64)
def source_digest(path: str, size: int, modified: int) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_key(path: Path) -> str:
    stat = path.stat()
    return source_digest(str(path.resolve()), stat.st_size, stat.st_mtime_ns)


class FrameReader:
    """Small sequential decoder cache; navigation and saving use identical pixels."""
    def __init__(self):
        self.lock = RLock()
        self.capture = None
        self.identity = None
        self.next_frame = 0
        self.cache = {}

    def read(self, path: Path, frame: int) -> np.ndarray:
        if not isinstance(frame, int) or frame < 0:
            raise ValueError("Frame must be a non-negative integer")
        stat = path.stat()
        identity = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
        with self.lock:
            if identity == self.identity and frame in self.cache:
                return self.cache[frame].copy()
            if identity != self.identity or frame < self.next_frame:
                if self.capture is not None:
                    self.capture.release()
                self.capture = cv2.VideoCapture(str(path))
                self.identity, self.next_frame, self.cache = identity, 0, {}
            if not self.capture.isOpened():
                raise ValueError("Could not open this recording")
            while self.next_frame < frame:
                if not self.capture.grab():
                    raise ValueError("Frame is outside this recording")
                self.next_frame += 1
            ok, image = self.capture.read()
            if not ok:
                raise ValueError("This frame could not be decoded")
            self.next_frame += 1
            self.cache[frame] = image
            while len(self.cache) > 8:
                self.cache.pop(next(iter(self.cache)))
            return image.copy()

    def close(self):
        with self.lock:
            if self.capture is not None:
                self.capture.release()
            self.capture, self.identity, self.cache = None, None, {}


def split_records(rows: list[dict], plan=None) -> tuple[list[dict], list[dict], dict]:
    """Keep whole groups apart, or use a disclosed temporal pilot holdout.

    A temporal split leaves a three-frame gap. It is never reported as a test
    of unseen recordings and never mirrors training examples into validation.
    """
    if plan and plan.get("mode") == "holdout_only":
        groups = {r["source_key"]: r.get("group") for r in rows if r.get("source_key")}
        held = held_out_groups(plan, groups)
        eligible = [r for r in rows if r.get("source_key") not in held and r.get("group") not in held]
        train, val, info = split_records(eligible)
        info.update(test=len(rows)-len(eligible), total=len(rows), planned_test_sources=len(plan["sources"]))
        info["message"] += " Reserved recordings stay out of training and validation."
        return train, val, info
    if plan is not None:
        return split_planned(rows,plan)
    groups = {}
    for row in rows:
        groups.setdefault(row.get("group") or row.get("source_key") or row["video_id"], []).append(row)
    positive_groups = [group for group, items in groups.items() if any(r["kind"] == "ball" for r in items)]
    if len(positive_groups) >= 2:
        # Favor a validation group near 20% of the labels. Choosing by a hash
        # or name alone can leave only a handful of frames for training.
        held_out = min(positive_groups, key=lambda group: (
            abs(len(groups[group]) / max(1, len(rows)) - .2),
            -sum(r["kind"] == "ball" for r in groups[group]),
            str(group),
        ))
        validation = groups[held_out]
        training = [r for group, items in groups.items() if group != held_out for r in items]
        info = {"mode": "source_groups", "held_out_group": held_out,
                "message": "One complete recording group is reserved for validation. Keep a further untouched recording for final evaluation."}
    elif positive_groups:
        group = positive_groups[0]
        ordered = sorted(groups[group], key=lambda r: (r.get("source_key", r["video_id"]), r.get("frame", round(r["time_s"] * r.get("fps", 30)))))
        # Restrict a temporal pilot to one actual source, even if its group
        # contains several clips from the same match.
        source = next(r.get("source_key", r["video_id"]) for r in ordered if r["kind"] == "ball")
        ordered = [r for r in ordered if r.get("source_key", r["video_id"]) == source]
        positive_indices = [i for i, row in enumerate(ordered) if row["kind"] == "ball"]
        cut = positive_indices[max(1, int(len(positive_indices) * .8))] if len(positive_indices) >= 2 else len(ordered)
        validation = ordered[cut:]
        boundary = validation[0].get("frame", round(validation[0]["time_s"] * validation[0].get("fps", 30))) if validation else 0
        val_ids = {r["id"] for r in validation}
        training = [r for r in rows if r["id"] not in val_ids and
                    (r.get("source_key", r["video_id"]) != source or
                     not validation or r.get("frame", round(r["time_s"] * r.get("fps", 30))) < boundary - 3)]
        info = {"mode": "temporal_pilot", "message": "Pilot only: validation uses a later portion of the same recording, with a three-frame gap. This cannot establish accuracy on new videos."}
    else:
        training, validation = list(rows), []
        info = {"mode": "insufficient", "message": "Save visible-ball examples before training."}
    ready = any(r["kind"] == "ball" for r in training) and any(r["kind"] == "ball" for r in validation)
    info.update(ready=ready, train=len(training), val=len(validation), groups=len(groups),
                positives=sum(r["kind"] == "ball" for r in rows), negatives=sum(r["kind"] == "no_ball" for r in rows),
                total=len(rows))
    if not ready and rows:
        info["message"] += " More separated ball frames are needed to form distinct training and validation sets. All saved labels are retained."
    return training, validation, info


class AnnotationStore:
    def __init__(self, root: Path, identify=None):
        self.root = root
        self.lock = RLock()
        self.identify = identify

    def split(self,rows=None):
        return split_records(self.records() if rows is None else rows,load_plan(self.root))

    def recording_role(self,key):
        return source_role(load_plan(self.root),key)

    def records(self) -> list[dict]:
        with self.lock:
            path = self.root / "annotations.jsonl"
            if not path.exists():
                return []
            rows = {}
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    if "source_key" not in row and self.identify:
                        try:
                            key, fps = self.identify(row["video_id"])
                            row.update(source_key=key, fps=fps, frame=round(row["time_s"] * fps), frame_exact=False)
                        except (ValueError, OSError):
                            pass  # Keep older labels even when their source is offline.
                    key = (row.get("source_key", row["video_id"]), row.get("frame", row["time_s"]))
                    rows[key] = row
                except (KeyError, ValueError):
                    continue
            return list(rows.values())

    def progress(self, key: str, data: dict | None = None) -> dict:
        with self.lock:
            path = self.root / "progress" / f"{key}.json"
            if data is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(".tmp")
                temporary.write_text(json.dumps(data), encoding="utf-8")
                temporary.replace(path)
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def save(self, path: Path, video_id: str, frame: int, fps: float, kind: str,
             box: list[float] | None, image: np.ndarray, group: str = "") -> dict:
        height, width = image.shape[:2]
        if kind not in {"ball", "no_ball"}:
            raise ValueError("Unknown annotation kind")
        coords, label = None, ""
        if kind == "ball":
            if box is None or len(box) != 4 or not np.isfinite(box).all():
                raise ValueError("Draw a tight box around the ball")
            x1, y1, x2, y2 = map(float, box)
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height) or min(x2-x1, y2-y1) < 2:
                raise ValueError("The ball box must be inside the image and at least 2 pixels wide and tall")
            coords = [x1, y1, x2, y2]
            label = f"0 {(x1+x2)/(2*width):.8f} {(y1+y2)/(2*height):.8f} {(x2-x1)/width:.8f} {(y2-y1)/height:.8f}\n"
        elif box is not None:
            raise ValueError("No-ball frames must not include a box")
        key = source_key(path)
        sample_id = hashlib.sha256(f"{key}:{frame}".encode()).hexdigest()[:32]
        row = {"id": sample_id, "source_key": key, "video_id": video_id, "source_video": path.name,
               "frame": frame, "frame_exact": True, "fps": fps, "time_s": frame/fps, "kind": kind, "box_px": coords,
               "group": group.strip() or key, "width": width, "height": height,
               "image": f"images/{sample_id}.jpg", "label": f"labels/{sample_id}.txt"}
        with self.lock:
            rows = self.records()
            # One label per source frame; revisiting a frame updates its label.
            rows = [r for r in rows if not (r.get("source_key", r["video_id"]) == key and r.get("frame") == frame)]
            # Group edits apply to the whole source, avoiding split leakage.
            for existing in rows:
                if existing.get("source_key") == key:
                    existing["group"] = row["group"]
            for directory in ("images", "labels"):
                (self.root / directory).mkdir(parents=True, exist_ok=True)
            ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 96])
            if not ok:
                raise ValueError("Could not save the frame")
            (self.root / row["image"]).write_bytes(encoded.tobytes())
            (self.root / row["label"]).write_text(label, encoding="utf-8")
            rows.append(row)
            temporary = self.root / "annotations.tmp"
            temporary.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            original = self.root / "annotations.jsonl"
            backup = self.root / "annotations.before_frame_studio.jsonl"
            if original.exists() and not backup.exists():
                shutil.copy2(original, backup)
            temporary.replace(self.root / "annotations.jsonl")
        return row

    def snapshot(self) -> dict:
        with self.lock:
            rows = self.records()
            if not rows:
                raise ValueError("Save at least one labeled frame first")
            plan=load_plan(self.root)
            training, validation, info = split_records(rows,plan)
            snapshot_id = uuid4().hex
            target = self.root / "snapshots" / snapshot_id
            assigned = {r["id"] for r in training + validation}
            excluded = [r for r in rows if r["id"] not in assigned]
            exported = []
            partitions=[("train",training),("val",validation)]
            if plan is None:
                partitions.append(("excluded",excluded))
            else:
                # Reserved evaluation pixels are never shipped to a training VM.
                (target/'reserved_labels.json').parent.mkdir(parents=True,exist_ok=True)
                reserved=[{k:r.get(k) for k in ('id','source_key','video_id','frame')} for r in excluded]
                (target/'reserved_labels.json').write_text(json.dumps(reserved,indent=2),encoding='utf-8')
                name = 'reserved_sources.json' if plan.get("mode") == "holdout_only" else 'split_plan.json'
                (target/name).write_text(json.dumps(plan,indent=2),encoding='utf-8')
            for split, items in partitions:
                for kind in ("images", "labels"):
                    (target / kind / split).mkdir(parents=True, exist_ok=True)
                for row in items:
                    for kind, field in (("images", "image"), ("labels", "label")):
                        source = self.root / row[field]
                        shutil.copy2(source, target / kind / split / source.name)
                    exported.append(dict(row, split=split, image=f"images/{split}/{Path(row['image']).name}",
                                         label=f"labels/{split}/{Path(row['label']).name}"))
            # Automatic pilots retain temporal-gap labels. Locked plans retain
            # reserved pixels only in the original annotation store.
            (target / "annotations.jsonl").write_text("".join(json.dumps(r)+"\n" for r in exported), encoding="utf-8")
            if plan is not None:
                info={**info,'saved_total':info['total'],'total':len(exported)}
            (target / "split.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
            (target / "data.yaml").write_text("path: .\ntrain: images/train\nval: images/val\nnames:\n  0: ball\n", encoding="utf-8")
            return {"id": snapshot_id, **info}
