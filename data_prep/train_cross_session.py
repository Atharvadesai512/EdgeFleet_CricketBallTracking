"""Fine-tune a separate candidate on a frozen cross-match training manifest.

Only the manifest's training rows are eligible. Validation is a separate
operator-labelled recording. No tracking outputs are read as training data.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil

import yaml

from data_prep.train_local_candidate import augment_cameras, digest
from umpire.dataset_split import held_out_groups, load_plan
from umpire.learning import ANNOTATIONS, BASE


def prepare(snapshot, output, validation, excluded):
    seed = json.loads(BASE.with_suffix(".training.json").read_text())
    if digest(BASE) != seed["checkpoint_sha256"]:
        raise ValueError("Starting checkpoint changed")
    held = {digest(path) for path in excluded}
    key = digest(validation)
    seen = set(seed["training_source_keys"])
    if key in held or seen.intersection(held | {key}):
        raise ValueError("Training, validation and evaluation recordings must be disjoint")
    annotations = [json.loads(line) for line in (ANNOTATIONS/"annotations.jsonl").read_text().splitlines()
                   if line.strip()]
    val = [r for r in annotations if r["source_key"] == key and r.get("frame_exact")]
    if not val or not any(r["kind"] == "ball" for r in val):
        raise ValueError("Need exact visible-ball validation labels")
    groups = {r.get("group") or key for r in val}
    plan = load_plan(ANNOTATIONS)
    reserved = held_out_groups(plan, {r["source_key"]: r.get("group") for r in annotations})
    if plan:
        for source, entry in plan["sources"].items():
            if entry["role"] == "test":
                reserved.update([source, entry["group"]])
            if source == key and entry["role"] != "val":
                raise ValueError("Validation source is reserved for another role")
    if reserved.intersection(seen | groups | {key} | set(seed["training_groups"])):
        raise ValueError("Reserved recording overlaps seed training or validation")
    if groups.intersection(seed["training_groups"]):
        raise ValueError("Validation session was already used for training")
    manifest = snapshot/"manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        train = [r for r in csv.DictReader(stream) if r["split"] == "train"]
    inventory = json.loads((snapshot.parent.parent/"holdout_manifests/existing_split_manifest.json").read_text())
    sources = {r["path"]: r["sha256"] for r in inventory["recordings"] if r["role"] == "train"}
    output.mkdir(parents=True, exist_ok=False)
    data = output/"data"
    used, sessions = set(), set()
    for split, rows, root in (("val", val, ANNOTATIONS), ("train", train, snapshot)):
        for folder in ("images", "labels"):
            (data/folder/split).mkdir(parents=True)
        for i, row in enumerate(rows):
            image, label = [(root/row[k]).resolve() for k in ("image", "label")]
            if not all(p.is_relative_to(root.resolve()) for p in (image, label)):
                raise ValueError("Sample outside snapshot")
            checksum = digest(image)
            if checksum in used:
                raise ValueError("Duplicate sample")
            if split == "train":
                if checksum != row["sha256"] or row["session"] in groups | reserved:
                    raise ValueError("Changed sample or overlapping session")
                source = sources.get(row["source_video"])
                if row["status"] == "publisher_crop_screened":
                    if not row["source_video"].startswith("roboflow/"):
                        raise ValueError("Unrecognized publisher source")
                elif source not in seen or row["status"] not in {"verified","corrected","accepted","empty"}:
                    raise ValueError("Unverified or undeclared recording")
                sessions.add(row["session"])
            empty = bool(int(row["negative"])) if split == "train" else row["kind"] == "no_ball"
            if empty != (not label.read_text().strip()):
                raise ValueError("Empty label mismatch")
            used.add(checksum)
            for folder, path in (("images", image), ("labels", label)):
                shutil.copyfile(path, data/folder/split/f"{i:05d}{path.suffix}")
    shutil.copytree(snapshot/"attribution", output/"attribution")
    for name in ("manifest.csv", "README.md"):
        shutil.copyfile(snapshot/name, output/name)
    # Give each small local target another scale/exposure without duplicating
    # the much larger supplementary publisher collection.
    local = [p for p in (data/"images/train").glob("*.jpg")
             if train[int(p.stem)]["status"] != "publisher_crop_screened"]
    views = augment_cameras(data, paths=local)
    config = data/"dataset.yaml"
    config.write_text(yaml.safe_dump(dict(path=data.as_posix(), names={0:"sports ball"},
                                          train="images/train", val="images/val")))
    info = dict(training_source_keys=sorted(seen), training_groups=sorted(sessions | set(seed["training_groups"])),
                validation_groups=sorted(groups), validation_key=key, excluded_keys=sorted(held),
                training_frames=len(train), views=views, validation_frames=len(val),
                starting_checkpoint_sha256=digest(BASE), manifest_sha256=digest(manifest),
                promotion_allowed=False, limitation="Publisher recording groups are not independently verified")
    (output/"split.json").write_text(json.dumps(info, indent=2))
    return config, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("--exclude", type=Path, nargs="+", required=True)
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()
    os.environ["YOLO_OFFLINE"] = "true"
    import torch
    from ultralytics import YOLO
    output = args.output.resolve()
    config, info = prepare(args.snapshot.resolve(), output, args.validation, args.exclude)
    model = YOLO(str(BASE))
    gpu = torch.cuda.is_available()
    model.train(data=str(config), project=str(output), name="run", device=0 if gpu else "cpu",
                epochs=args.epochs, batch=4, imgsz=960, workers=0, seed=37, freeze=11,
                amp="bf16" if gpu and torch.cuda.is_bf16_supported() else False,
                optimizer="AdamW", lr0=.00008, lrf=.12, warmup_epochs=.25, warmup_bias_lr=.0002,
                mosaic=0, close_mosaic=0, scale=.28, translate=.07, degrees=4,
                fliplr=.5, hsv_h=.03, hsv_s=.4, hsv_v=.4, plots=False, verbose=False)
    for path in [Path(model.trainer.best), Path(model.trainer.last)]:
        path.with_suffix(".training.json").write_text(json.dumps(
            dict(info, checkpoint_sha256=digest(path)), indent=2))


if __name__ == "__main__":
    main()
