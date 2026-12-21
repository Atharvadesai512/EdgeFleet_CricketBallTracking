"""Merge three saved annotation exports into a frozen, recording-grouped Kaggle package.

The earlier Phoenix validation remains untouched. Both new YouTube recordings
are training sources. This script does not train or replace the app detector.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import re
from zipfile import ZIP_STORED, ZipFile

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
PREFIX = "ball_dataset/"
ROUND = "round7_angles_20261212"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(archive: ZipFile, name: str):
    return json.loads(archive.read(PREFIX + name))


def rows_from(archive: ZipFile) -> list[dict]:
    return [json.loads(line) for line in archive.read(PREFIX + "annotations.jsonl").splitlines() if line.strip()]


def audit_row(row: dict, archive: ZipFile, names: set[str], target_split: str) -> tuple[bytes, bytes]:
    if row.get("kind") not in {"ball", "no_ball"} or row.get("split") != target_split:
        raise ValueError(f"Unexpected label or split for {row.get('id')}")
    if not re.fullmatch(r"[0-9a-f]{32}", row["id"]) or not re.fullmatch(r"[0-9a-f]{64}", row["source_key"]):
        raise ValueError(f"Invalid sample or source identity: {row.get('id')}")
    if not isinstance(row.get("frame"), int) or row["frame"] < 0 or not row.get("group"):
        raise ValueError(f"Missing frame or recording group: {row['id']}")
    for field, extension in (("image", ".jpg"), ("label", ".txt")):
        member = PREFIX + row[field]
        if (member not in names or Path(member).name != row["id"] + extension
                or ".." in Path(member).parts):
            raise ValueError(f"Missing or unsafe {field} for {row['id']}")
    image = archive.read(PREFIX + row["image"])
    label = archive.read(PREFIX + row["label"])
    try:
        with Image.open(BytesIO(image)) as opened:
            if opened.size != (row["width"], row["height"]):
                raise ValueError("JPEG dimensions differ from annotation")
            opened.verify()
    except Exception as exc:
        raise ValueError(f"Corrupt or mismatched image for {row['id']}: {exc}") from exc
    lines = label.decode("utf-8").strip().splitlines()
    if row["kind"] == "no_ball":
        if lines or row.get("box_px") is not None:
            raise ValueError(f"No-ball frame has a positive box: {row['id']}")
    else:
        if len(lines) != 1 or not isinstance(row.get("box_px"), list) or len(row["box_px"]) != 4:
            raise ValueError(f"Ball frame needs exactly one box: {row['id']}")
        values = lines[0].split()
        if len(values) != 5 or values[0] != "0":
            raise ValueError(f"Expected one class-0 ball: {row['id']}")
        x, y, w, h = map(float, values[1:])
        x1, y1, x2, y2 = map(float, row["box_px"])
        width, height = row["width"], row["height"]
        if (not all(map(math.isfinite, (x, y, w, h, x1, y1, x2, y2)))
                or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height)
                or min(x2-x1, y2-y1) < 2
                or min(w, h) <= 0
                or max(abs(x-(x1+x2)/(2*width)), abs(y-(y1+y2)/(2*height)),
                       abs(w-(x2-x1)/width), abs(h-(y2-y1)/height)) > 1e-5):
            raise ValueError(f"Invalid or inconsistent box: {row['id']}")
    return image, label


def notebook(package: dict) -> bytes:
    def cell(kind, source, name):
        value = {"cell_type": kind, "metadata": {}, "source": source, "id": name}
        if kind == "code":
            value.update(execution_count=None, outputs=[])
        return value

    intro = f"""# Round 7: more camera angles, one held-out turf recording

This is a **candidate** trained from the original COCO YOLO26s checkpoint.
It does not replace the model in the app. The package contains
**{package['counts']['train']} training frames** and
**{package['counts']['val']} separate Phoenix validation frames**.
Both newly labeled YouTube recordings are in training. Validation images are
never augmented. The video label ZIPs have already been merged locally: attach
only `{package['archive_name']}` as a **private** Kaggle input.

1. In a fresh private Kaggle notebook, import this notebook and attach the
   package ZIP using **Add Input → Upload**. Remove older ball datasets.
2. Set **Settings → Accelerator → GPU** and enable Internet for the package install.
3. Run the cells in order. Check the verification counts before the training cell.
4. Download the result ZIP from Outputs, then stop the GPU session. Send the
   complete result ZIP back for matched tracking and bounce evaluation.

Do not use **Save & Run All** after an interactive run: that would train again.
"""
    setup = f"""from pathlib import Path
from uuid import uuid4
import hashlib, json, shutil, zipfile

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

root=Path('/kaggle/input')
extracted=[p.parent for p in root.rglob('training_package.json')
           if (p.parent/'annotations.jsonl').is_file() and (p.parent/'base_yolo26s.pt').is_file()]
archives=[]
if not extracted:
    for path in root.rglob('*.zip'):
        with zipfile.ZipFile(path) as z:
            if 'ball_dataset/training_package.json' in z.namelist():
                archives.append(path)
assert len(extracted)+len(archives)==1, 'Attach exactly one Round 7 package and remove older ball datasets.'
destination=Path('/kaggle/working')/('round7_'+uuid4().hex[:8])
if extracted:
    shutil.copytree(extracted[0],destination/'ball_dataset')
else:
    destination.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(archives[0]) as z:
        for info in z.infolist():
            assert (destination/info.filename).resolve().is_relative_to(destination.resolve()), 'Unsafe ZIP path'
        z.extractall(destination)
dataset=destination/'ball_dataset'
package=json.loads((dataset/'training_package.json').read_text())
split=json.loads((dataset/'split.json').read_text())
assert package['round']=={ROUND!r}
assert split['ready'] and split['train']=={package['counts']['train']} and split['val']=={package['counts']['val']}
assert package['counts']['train_ball']=={package['counts']['train_ball']}
assert package['counts']['val_ball']=={package['counts']['val_ball']}
for filename,key in [('annotations.jsonl','annotations_sha256'),
                     ('train_ball_yolo26.py','training_script_sha256'),
                     ('base_yolo26s.pt','starting_checkpoint_sha256')]:
    assert sha256(dataset/filename)==package[key], f'Fingerprint mismatch: {{filename}}'
print('VERIFIED ROUND 7:',dataset)
print('Train:',split['train'],'| validation:',split['val'])
print('Starting checkpoint: original COCO YOLO26s')
"""
    install = "%pip install -q ultralytics==8.4.227 pyyaml\n"
    train = """import importlib.util, torch
assert torch.cuda.is_available(), 'Select a GPU accelerator. Training has not started.'
print('GPU:',torch.cuda.get_device_name(0))
spec=importlib.util.spec_from_file_location('ball_training',dataset/'train_ball_yolo26.py')
training=importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)
weights=dataset/'base_yolo26s.pt'
training.checkpoint_sources(dataset,str(weights))
output=Path('/kaggle/working/ball_runs')/('round7_'+uuid4().hex[:8])
training.train(dataset,str(weights),output,device='0',epochs=30,
               imgsz=960,lr0=0.0005,small_ball_crops=True)
"""
    finish = """assert (output/'weights/best.pt').is_file(), 'No best.pt found; inspect the training log.'
shutil.copy2(dataset/'training_package.json',output/'training_package.json')
result=Path(shutil.make_archive('/kaggle/working/ball_training_results_'+output.name,
                                'zip',output))
print('DOWNLOAD FROM OUTPUTS:',result.name)
print('Download the complete ZIP, then stop the GPU session. Return it for matched evaluation.')
"""
    cells = [cell("markdown", intro, "round7-intro"), cell("code", setup, "round7-verify"),
             cell("code", install, "round7-install"), cell("code", train, "round7-train"),
             cell("code", finish, "round7-package")]
    return (json.dumps({"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3",
                "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}, indent=2)+"\n").encode()


def prepare(prior: Path, user: Path, friend: Path, output: Path, notebook_path: Path, seed: Path) -> dict:
    inputs = [("prior", prior), ("user", user), ("friend", friend)]
    for name, path in inputs:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name} annotation ZIP: {path}")
    if not seed.is_file():
        raise FileNotFoundError(f"Missing starting checkpoint: {seed}")
    if output.exists():
        raise FileExistsError(f"Will not overwrite existing package: {output}")
    archives = {name: ZipFile(path) for name, path in inputs}
    try:
        previous = rows_from(archives["prior"])
        previous_split = read_json(archives["prior"], "split.json")
        plan = deepcopy(read_json(archives["prior"], "split_plan.json"))
        if (previous_split.get("mode") != "locked_source_groups" or not previous_split.get("ready")
                or previous_split.get("validation_groups") != ["phoenix-validation-session"]):
            raise ValueError("The previous export does not contain the locked Phoenix validation split")
        counts = Counter((r["split"], r["kind"]) for r in previous)
        if counts[("val", "ball")] != 79 or counts[("val", "no_ball")] != 17:
            raise ValueError("The previous validation set changed")
        sources = {}
        manifests = {}
        all_rows = []
        for name, _ in inputs:
            archive = archives[name]
            names = set(archive.namelist())
            if name == "prior":
                rows = previous
            else:
                manifest = read_json(archive, "source.json")
                manifests[name] = manifest
                rows = rows_from(archive)
                if (not rows or manifest.get("saved_ball", 0) < 1
                        or manifest.get("saved_no_ball", 0) < 1
                        or len(rows) != manifest["saved_ball"] + manifest["saved_no_ball"]):
                    raise ValueError(f"Empty or inconsistent {name} labels")
                if {r["source_key"] for r in rows} != {manifest["source_key"]}:
                    raise ValueError(f"Source identity differs in {name} manifest")
                if {r["group"] for r in rows} != {manifest["group"]}:
                    raise ValueError(f"Recording group differs in {name} manifest")
                if name == "user" and "LCsbDhufvQg" not in manifest["source_url"]:
                    raise ValueError("User ZIP does not identify the assigned YouTube recording")
                if name == "friend" and "ckJQnHg0rno" not in manifest["source_url"]:
                    raise ValueError("Friend ZIP does not identify the assigned YouTube recording")
                plan["sources"][manifest["source_key"]] = {"name": manifest["source_video"],
                    "filename": manifest["source_video"], "group": manifest["group"], "role": "train"}
            for row in rows:
                item = dict(row)
                if name != "prior":
                    if item.get("split") != "unassigned":
                        raise ValueError("A new source has already been assigned to another split")
                    item["split"] = "train"
                identity = (item["source_key"], item["frame"])
                if identity in sources:
                    raise ValueError(f"Duplicate source frame across ZIPs: {identity}")
                sources[identity] = name
                all_rows.append((name, row, item))
        ids = [item["id"] for _, _, item in all_rows]
        if len(ids) != len(set(ids)):
            raise ValueError("Sample IDs collide across ZIPs")
        train_groups = {r["group"] for _, _, r in all_rows if r["split"] == "train"}
        val_groups = {r["group"] for _, _, r in all_rows if r["split"] == "val"}
        if val_groups != {"phoenix-validation-session"} or train_groups & val_groups:
            raise ValueError("Training and validation recording groups overlap")
        counts = Counter((item["split"], item["kind"]) for _, _, item in all_rows)
        summary = {"train": counts[("train", "ball")] + counts[("train", "no_ball")],
                   "train_ball": counts[("train", "ball")], "train_no_ball": counts[("train", "no_ball")],
                   "val": counts[("val", "ball")] + counts[("val", "no_ball")],
                   "val_ball": counts[("val", "ball")], "val_no_ball": counts[("val", "no_ball")],
                   "total": len(all_rows), "groups": len(train_groups | val_groups)}
        script = (ROOT / "data_prep/train_ball_yolo26.py").read_bytes()
        annotation_bytes = b"".join(json.dumps(row, separators=(",", ":")).encode()+b"\n"
                                    for _, _, row in all_rows)
        package = {"round": ROUND, "archive_name": output.name,
                   "input_zips": {name: {"file": path.name, "sha256": sha256_file(path)} for name, path in inputs},
                   "counts": summary, "training_groups": sorted(train_groups),
                   "validation_groups": sorted(val_groups),
                   "starting_checkpoint": "original COCO YOLO26s",
                   "starting_checkpoint_sha256": sha256_file(seed),
                   "annotations_sha256": hashlib.sha256(annotation_bytes).hexdigest(),
                   "training_script_sha256": hashlib.sha256(script).hexdigest(),
                   "augmentation": {"focused_crop_per_positive": True,
                                    "mild_motion_blur_on_half_of_crops": True,
                                    "hard_negative_crops_from_labeled_empty_frames": True,
                                    "hsv_h": .005, "hsv_s": .25, "hsv_v": .3,
                                    "mosaic": .2, "scale": .2, "fliplr": .5,
                                    "flipud": 0, "mixup": 0, "close_mosaic": 5,
                                    "validation_augmented": False},
                   "epochs": 30, "imgsz": 960, "lr0": .0005,
                   "note": "Candidate only. Evaluate on untouched clips before promoting."}
        split = {"mode": "locked_source_groups", "plan_name": "Round 7 angles; Phoenix validation",
                 "ready": True, "train": summary["train"], "val": summary["val"],
                 "train_positives": summary["train_ball"], "val_positives": summary["val_ball"],
                 "positives": summary["train_ball"]+summary["val_ball"],
                 "negatives": summary["train_no_ball"]+summary["val_no_ball"],
                 "total": summary["total"], "groups": summary["groups"],
                 "validation_groups": sorted(val_groups),
                 "message": "New angle labels train the candidate; the Phoenix recording remains validation only."}
        plan["name"] = split["plan_name"]
        notebook_bytes = notebook(package)
        output.parent.mkdir(parents=True, exist_ok=True)
        notebook_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".partial")
        try:
            with ZipFile(temporary, "w", compression=ZIP_STORED, allowZip64=True) as destination:
                for index, (name, original, item) in enumerate(all_rows, 1):
                    image, label = audit_row(original, archives[name], set(archives[name].namelist()), original["split"])
                    target = item["split"]
                    destination.writestr(PREFIX + f"images/{target}/{item['id']}.jpg", image)
                    destination.writestr(PREFIX + f"labels/{target}/{item['id']}.txt", label)
                    item["image"] = f"images/{target}/{item['id']}.jpg"
                    item["label"] = f"labels/{target}/{item['id']}.txt"
                    if index % 250 == 0:
                        print(f"Audited and packed {index}/{len(all_rows)} frames", flush=True)
                # Rebuild annotations after canonicalizing the output paths.
                annotation_bytes = b"".join(json.dumps(item, separators=(",", ":")).encode()+b"\n"
                                            for _, _, item in all_rows)
                package["annotations_sha256"] = hashlib.sha256(annotation_bytes).hexdigest()
                destination.writestr(PREFIX + "annotations.jsonl", annotation_bytes)
                destination.writestr(PREFIX + "split.json", json.dumps(split, indent=2))
                destination.writestr(PREFIX + "split_plan.json", json.dumps(plan, indent=2))
                destination.writestr(PREFIX + "data.yaml", "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: sports ball\n")
                destination.writestr(PREFIX + "train_ball_yolo26.py", script)
                destination.writestr(PREFIX + "base_yolo26s.pt", seed.read_bytes())
                destination.writestr(PREFIX + "base_yolo26s.training.json", json.dumps({
                    "stage": "original_coco_yolo26s", "training_source_keys": [],
                    "training_groups": [], "checkpoint_sha256": package["starting_checkpoint_sha256"]}, indent=2))
                for name, manifest in manifests.items():
                    destination.writestr(PREFIX + f"source_manifests/{name}.json", json.dumps(manifest, indent=2))
                destination.writestr(PREFIX + "training_package.json", json.dumps(package, indent=2))
                destination.writestr(PREFIX + notebook_path.name, notebook_bytes)
                destination.writestr(PREFIX + "README.txt",
                    "Round 7 candidate package. Import train_ball_round7_kaggle.ipynb in a private Kaggle notebook, "
                    "attach this ZIP as its only ball dataset, and follow the notebook. Only saved frames are present. "
                    "The Phoenix recording is validation only; both new YouTube recordings are training only. "
                    "The trained checkpoint must be compared on untouched clips before promotion.\n")
            temporary.replace(output)
            notebook_path.write_bytes(notebook_bytes)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        return {"package": str(output), "notebook": str(notebook_path), "counts": summary,
                "package_size_bytes": output.stat().st_size, "input_zips": package["input_zips"]}
    finally:
        for archive in archives.values():
            archive.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, default=ROOT / "datasets/ball_annotations/exports/prior.zip")
    parser.add_argument("--user", type=Path, default=ROOT / "datasets/ball_annotations/exports/user.zip")
    parser.add_argument("--friend", type=Path, default=ROOT / "datasets/ball_annotations/exports/friend.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "datasets/ball_annotations/exports/ball_dataset_round7_angles_20261212.zip")
    parser.add_argument("--notebook", type=Path, default=ROOT / "data_prep/train_ball_round7_kaggle.ipynb")
    parser.add_argument("--seed", type=Path, default=ROOT / "models/yolo26s.pt")
    args = parser.parse_args()
    print(json.dumps(prepare(args.prior, args.user, args.friend, args.output, args.notebook, args.seed), indent=2))


if __name__ == "__main__":
    main()
