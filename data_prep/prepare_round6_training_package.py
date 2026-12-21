"""Audit a frozen annotation export and package a COCO-start Kaggle run.

This creates a candidate-training input only. It never changes the app's model
or the source export. Focused crops and online augmentations run in the notebook.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import zipfile


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets/ball_annotations/exports/ball_dataset_round6_source.zip"
SEED = ROOT / "models/yolo26s.pt"
OUTPUT = ROOT / "datasets/ball_annotations/exports/ball_dataset_round6_coco_20261210.zip"
NOTEBOOK = ROOT / "data_prep/train_ball_round6_kaggle.ipynb"
MANIFESTS = (
    ROOT / "datasets/ball_annotations/batches/youtube_mixed_20261210/manifest.json",
    ROOT / "datasets/ball_annotations/batches/youtube_ball_focus_20261210/manifest.json",
)
PREFIX = "ball_dataset/"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def audit(source: zipfile.ZipFile) -> dict:
    names = set(source.namelist())
    if any(not name.startswith(PREFIX) or ".." in Path(name).parts for name in names):
        raise ValueError("Unexpected path in annotation ZIP")
    rows = [json.loads(line) for line in source.read(PREFIX + "annotations.jsonl").decode().splitlines()
            if line.strip()]
    split = json.loads(source.read(PREFIX + "split.json"))
    plan = json.loads(source.read(PREFIX + "split_plan.json"))
    if not split.get("ready") or split.get("train") != 1010 or split.get("val") != 96:
        raise ValueError("Expected the 1010-train / 96-val focused export")
    if len(rows) != 1106 or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Annotation count or ID mismatch")
    if len({(row["source_key"], row["frame"]) for row in rows}) != len(rows):
        raise ValueError("Repeated source frame in export")
    counts = Counter((row["split"], row["kind"]) for row in rows)
    if counts != Counter({("train", "ball"): 302, ("train", "no_ball"): 708,
                         ("val", "ball"): 79, ("val", "no_ball"): 17}):
        raise ValueError(f"Unexpected train/validation label counts: {counts}")
    groups = {role: {row["group"] for row in rows if row["split"] == role}
              for role in ("train", "val")}
    if groups["train"] & groups["val"] or groups["val"] != {"phoenix-validation-session"}:
        raise ValueError("Recording-group leakage or changed validation source")
    focused = [row for row in rows if row["video_id"] == "upload:youtube_ball_focus_20261210.mp4"]
    if len(focused) != 210 or sum(row["kind"] == "ball" for row in focused) != 72:
        raise ValueError("The focused YouTube batch is missing or changed")
    for row in rows:
        split_name = row["split"]
        image_name = PREFIX + row["image"]
        label_name = PREFIX + row["label"]
        if image_name not in names or label_name not in names:
            raise ValueError(f"Image or label missing for {row['id']}")
        if not image_name.startswith(PREFIX + f"images/{split_name}/"):
            raise ValueError("Image split differs from annotation split")
        lines = source.read(label_name).decode().strip().splitlines()
        if row["kind"] == "ball" and not lines:
            raise ValueError(f"Positive frame has no box: {row['id']}")
        if row["kind"] == "no_ball" and lines:
            raise ValueError(f"Negative frame has a box: {row['id']}")
        for line in lines:
            values = line.split()
            if len(values) != 5 or values[0] != "0":
                raise ValueError(f"Invalid one-class label: {row['id']}")
            x, y, w, h = map(float, values[1:])
            epsilon = 1e-6  # Eight-decimal YOLO text can round an edge beyond 1 by ~5e-9.
            if not (0 < w <= 1 and 0 < h <= 1 and -epsilon <= x-w/2 < x+w/2 <= 1+epsilon
                    and -epsilon <= y-h/2 < y+h/2 <= 1+epsilon):
                raise ValueError(f"Box outside image: {row['id']}")
    for entry in plan["sources"].values():
        if entry.get("filename") in {"youtube_mixed_20261210.mp4", "youtube_ball_focus_20261210.mp4"}:
            if entry["role"] != "train" or entry["group"] != "youtube-mixed-2026-12-10-training":
                raise ValueError("YouTube recording split changed")
    return {"rows": len(rows), "train": 1010, "train_ball": 302, "train_no_ball": 708,
            "val": 96, "val_ball": 79, "val_no_ball": 17,
            "focused_batch_ball": 72, "focused_batch_no_ball": 138,
            "validation_groups": sorted(groups["val"])}


def cell(kind: str, source: str, name: str) -> dict:
    result = {"cell_type": kind, "metadata": {}, "source": source, "id": name}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def notebook(package: dict) -> bytes:
    markdown = """# Round 6 — COCO YOLO26s on our labeled turf frames

This run starts from the **original YOLO26s COCO checkpoint**, the strongest
verified tracker in our current Phoenix comparison. It trains a separate
candidate and does not replace the app model.

The frozen package contains **1,010 training frames** (302 ball, 708 absent)
and **96 Phoenix validation frames** (79 ball, 17 absent). The two YouTube
annotation batches belong to training. Validation stays unaugmented.

The training script adds one focused crop for each usable positive training
frame and mildly blurs half those crops. During training it also applies mild
HSV lighting/color changes, scaling, horizontal flips, and limited mosaic.
These transformations are never applied to validation images.

1. Keep this notebook and the dataset private. Attach only
   `ball_dataset_round6_coco_20261210.zip` using **Add Input → Upload**.
2. After the upload completes, set **Settings → Accelerator → GPU** and turn on
   Internet for package installation. Run all cells in order.
3. Download the result ZIP from `/kaggle/working` in Outputs before ending the
   GPU session. Send back the complete result ZIP for matched evaluation.

Do not use **Save & Run All** after an interactive run unless you intend to
train a second time in a separate session. Kaggle GPU availability and quotas
are controlled by Kaggle.
"""
    load = """from pathlib import Path
from uuid import uuid4
import hashlib, json, shutil, zipfile

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def load_package(input_root):
    root=Path(input_root)
    extracted=[p.parent for p in root.rglob('training_package.json')
               if (p.parent/'annotations.jsonl').is_file() and (p.parent/'base_yolo26s.pt').is_file()]
    if extracted:
        assert len(extracted)==1, 'Attach one Round 6 dataset only.'
        destination=Path('/kaggle/working')/('round6_'+uuid4().hex[:8])
        shutil.copytree(extracted[0],destination/'ball_dataset')
    else:
        archives=[]
        for path in root.rglob('*.zip'):
            with zipfile.ZipFile(path) as z:
                if 'ball_dataset/training_package.json' in z.namelist():
                    archives.append(path)
        assert len(archives)==1, 'Attach exactly one Round 6 ZIP through Add Input.'
        destination=Path('/kaggle/working')/('round6_'+uuid4().hex[:8])
        destination.mkdir(parents=True,exist_ok=False)
        with zipfile.ZipFile(archives[0]) as z:
            for info in z.infolist():
                assert (destination/info.filename).resolve().is_relative_to(destination.resolve()), 'Unsafe ZIP path'
            z.extractall(destination)
    dataset=destination/'ball_dataset'
    package=json.loads((dataset/'training_package.json').read_text())
    split=json.loads((dataset/'split.json').read_text())
    assert package['round']=='round6_coco_20261210'
    assert split['ready'] and split['train']==1010 and split['val']==96
    for filename,key in [('annotations.jsonl','annotations_sha256'),
                         ('train_ball_yolo26.py','training_script_sha256'),
                         ('base_yolo26s.pt','starting_checkpoint_sha256')]:
        assert sha256(dataset/filename)==package[key], f'Fingerprint mismatch: {filename}'
    assert package['counts']['train_ball']==302 and package['counts']['val_ball']==79
    print('Verified Round 6 package:',dataset)
    print('Training:',split['train'],'frames; validation:',split['val'],'frames')
    print('Starting checkpoint: original COCO YOLO26s')
    print('Augmentation:',json.dumps(package['augmentation'],indent=2))
    return dataset,package

dataset,package=load_package('/kaggle/input')
"""
    install = "%pip install -q ultralytics==8.4.227 pyyaml\n"
    run = """import importlib.util, torch
assert torch.cuda.is_available(), 'Select a GPU accelerator; no training has started.'
print('GPU:',torch.cuda.get_device_name(0))
spec=importlib.util.spec_from_file_location('ball_training',dataset/'train_ball_yolo26.py')
training=importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)
weights=dataset/'base_yolo26s.pt'
training.checkpoint_sources(dataset,str(weights))
EPOCHS=30
IMAGE_SIZE=960
LEARNING_RATE=0.0005
output=Path('/kaggle/working/ball_runs')/('round6_'+uuid4().hex[:8])
print('Training candidate:',output)
training.train(dataset,str(weights),output,device='0',epochs=EPOCHS,
               imgsz=IMAGE_SIZE,lr0=LEARNING_RATE,small_ball_crops=True)
"""
    pack = """assert (output/'weights/best.pt').is_file(), 'No best.pt found; inspect training log.'
shutil.copy2(dataset/'training_package.json',output/'training_package.json')
result=Path(shutil.make_archive('/kaggle/working/ball_training_results_'+output.name,
                                'zip',output))
print('DOWNLOAD FROM OUTPUTS:',result.name)
print('Save this entire ZIP and send it back for matched tracking and bounce evaluation.')
print('Stop the GPU session only after the download is complete.')
"""
    cells = [cell("markdown", markdown, "round6-intro"),
             cell("code", load, "round6-verify"),
             cell("code", install, "round6-install"),
             cell("code", run, "round6-train"),
             cell("code", pack, "round6-package")]
    document = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3",
                                                   "language": "python", "name": "python3"},
                                        "language_info": {"name": "python"}},
                "nbformat": 4, "nbformat_minor": 5}
    return (json.dumps(document, indent=2) + "\n").encode()


def main() -> None:
    if not SOURCE.is_file() or not SEED.is_file():
        raise FileNotFoundError("Missing annotation ZIP or original COCO checkpoint")
    with zipfile.ZipFile(SOURCE) as source:
        counts = audit(source)
        annotation_bytes = source.read(PREFIX + "annotations.jsonl")
        training_bytes = source.read(PREFIX + "train_ball_yolo26.py")
        if training_bytes != (ROOT / "data_prep/train_ball_yolo26.py").read_bytes():
            raise ValueError("Export training script differs from local audited script")
        augmentation = {"focused_crop_per_positive": True,
                        "mild_motion_blur_on_half_of_crops": True,
                        "hsv_h": .005, "hsv_s": .25, "hsv_v": .3,
                        "mosaic": .2, "scale": .2, "fliplr": .5,
                        "flipud": 0, "mixup": 0, "close_mosaic": 5,
                        "validation_augmented": False}
        package = {"round": "round6_coco_20261210",
                   "source_export": SOURCE.name,
                   "source_export_sha256": file_digest(SOURCE),
                   "starting_checkpoint": "original COCO YOLO26s",
                   "starting_checkpoint_sha256": file_digest(SEED),
                   "annotations_sha256": digest(annotation_bytes),
                   "training_script_sha256": digest(training_bytes),
                   "counts": counts, "augmentation": augmentation,
                   "epochs": 30, "imgsz": 960, "lr0": .0005,
                   "note": "Candidate only; compare with current tracker on untouched clips before promotion."}
        NOTEBOOK.write_bytes(notebook(package))
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        if OUTPUT.exists():
            raise FileExistsError(OUTPUT)
        with zipfile.ZipFile(OUTPUT, "w", allowZip64=True) as result:
            for info in source.infolist():
                name = info.filename
                if name in {PREFIX + "friend_candidate.pt", PREFIX + "friend_candidate.training.json",
                            PREFIX + "train_ball_on_kaggle.ipynb", PREFIX + "train_ball_yolo26.ipynb",
                            PREFIX + "README.txt", PREFIX + "data.yaml"}:
                    continue
                with source.open(info) as incoming, result.open(name, "w", force_zip64=True) as outgoing:
                    shutil.copyfileobj(incoming, outgoing, 1024 * 1024)
            with SEED.open("rb") as incoming, result.open(PREFIX + "base_yolo26s.pt", "w", force_zip64=True) as outgoing:
                shutil.copyfileobj(incoming, outgoing, 1024 * 1024)
            sidecar = {"stage": "original_coco_yolo26s", "training_source_keys": [],
                       "training_groups": [], "checkpoint_sha256": package["starting_checkpoint_sha256"]}
            result.writestr(PREFIX + "base_yolo26s.training.json", json.dumps(sidecar, indent=2))
            result.writestr(PREFIX + "data.yaml",
                            "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: sports ball\n")
            result.writestr(PREFIX + "training_package.json", json.dumps(package, indent=2))
            result.writestr(PREFIX + NOTEBOOK.name, NOTEBOOK.read_bytes())
            for manifest in MANIFESTS:
                result.write(manifest, PREFIX + "source_manifests/" + manifest.parent.name + ".json")
            result.writestr(PREFIX + "README.txt",
                            "Round 6 COCO-start candidate. Use train_ball_round6_kaggle.ipynb with this ZIP.\n"
                            "1010 train (302 ball, 708 absent); 96 separate Phoenix validation "
                            "(79 ball, 17 absent).\nTraining adds focused crops and mild blur; YOLO "
                            "adds HSV, scale, flip and limited mosaic. Validation is never augmented.\n"
                            "The current app checkpoint is unchanged. Return the entire result ZIP for evaluation.\n")
    print(json.dumps({"output": str(OUTPUT), "notebook": str(NOTEBOOK),
                      "counts": counts, "source_sha256": package["source_export_sha256"],
                      "seed_sha256": package["starting_checkpoint_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
