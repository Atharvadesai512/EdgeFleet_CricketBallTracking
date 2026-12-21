"""Fine-tune a separate YOLO26 ball candidate from a frozen annotation snapshot."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from uuid import uuid4


def ball_class_name(names):
    """Keep the seed's ball name so Ultralytics transfers its classifier row."""
    names = names.values() if isinstance(names, dict) else names
    normalized = {str(name).strip().lower() for name in names}
    if 'ball' in normalized:
        return 'ball'
    if 'sports ball' in normalized:
        return 'sports ball'
    raise ValueError('Starting checkpoint has no ball or sports ball class')


def _group(row):
    return row.get("group") or row.get("source_key")


def _check_pilot(training, validation, split):
    """Allow only the disclosed chronological holdout of one recording."""
    keys = {r.get("source_key") for r in validation}
    if len(keys) != 1 or not all(keys):
        raise ValueError("A temporal pilot needs one identifiable validation recording.")
    source = next(iter(keys))
    earlier = [r for r in training if r.get("source_key") == source]
    same_recording = earlier + validation
    if (not earlier or len({_group(r) for r in same_recording}) != 1
            or not split.get("ready") or split.get("train") != len(training)
            or split.get("val") != len(validation)
            or not all(any(r.get("kind") == "ball" for r in part) for part in (earlier, validation))):
        raise ValueError("Invalid temporal pilot. Prepare a new snapshot with separated visible-ball frames.")
    frames = [r.get("frame") for r in same_recording]
    if (any(type(f) is not int or f < 0 for f in frames) or len(set(frames)) != len(frames)
            or min(r["frame"] for r in validation) - max(r["frame"] for r in earlier) <= 3):
        raise ValueError("Pilot validation must follow training with a gap of at least three unused frames.")


def checkpoint_lineage(dataset: Path, weights: str):
    """Validate the seed and the current split separately, then combine their lineage."""
    metadata = Path(weights).with_suffix(".training.json")
    previous = json.loads(metadata.read_text(encoding="utf-8")) if metadata.is_file() else {}
    known = set(previous.get("training_source_keys", []))
    annotations = dataset / "annotations.jsonl"
    rows = [json.loads(line) for line in annotations.read_text(encoding="utf-8").splitlines() if line.strip()] if annotations.is_file() else []
    training = [r for r in rows if r.get("split") == "train"]
    validation = [r for r in rows if r.get("split") == "val"]
    validation_sources = {r["source_key"] for r in validation if r.get("source_key")}
    if known & validation_sources:
        raise ValueError("Validation includes footage already used to train the starting checkpoint. "
                         "Choose the original YOLO26s base for this split, or reserve a new recording for validation.")
    inherited = set(previous.get("training_groups", []))
    inherited.update(_group(r) for r in rows if r.get("source_key") in known)
    validation_groups = {_group(r) for r in validation if _group(r)}
    if inherited & validation_groups:
        raise ValueError("Validation includes a recording group already used for training by the starting "
                         "checkpoint. Choose the original base model or reserve a new session.")

    current = {r["source_key"] for r in training if r.get("source_key")}
    groups = {_group(r) for r in training if _group(r)}
    path = dataset / "split.json"
    split = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if split.get("mode") == "temporal_pilot" and not (dataset / "split_plan.json").exists():
        _check_pilot(training, validation, split)
    elif current & validation_sources or groups & validation_groups:
        raise ValueError("Validation includes a recording group already used for training. "
                         "Keep clips from the same session together.")
    return sorted(known | current), sorted(g for g in inherited | groups if g)


def checkpoint_sources(dataset: Path, weights: str):
    return checkpoint_lineage(dataset, weights)[0]


def checkpoint_groups(dataset: Path, weights: str):
    return checkpoint_lineage(dataset, weights)[1]


def _bright_negative_patch(image):
    """Locate one compact bright lookalike in a human-labelled empty frame."""
    import cv2
    import numpy as np

    height, width = image.shape[:2]
    scale = min(1.0, 960 / width)
    sample = cv2.resize(image, (round(width * scale), round(height * scale))) if scale < 1 else image
    gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    local_brightness = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    mask = ((gray >= 100) & (local_brightness >= 20)).astype(np.uint8)
    count, _, components, centers = cv2.connectedComponentsWithStats(mask, 8)
    choices = []
    for index in range(1, count):
        x, y, w, h, area = components[index]
        if not (2 <= area <= 180 and 2 <= w <= 32 and 2 <= h <= 32):
            continue
        if centers[index][1] < gray.shape[0] * .18:
            continue
        score = float(local_brightness[y:y+h, x:x+w].max()) * min(area, 30) ** .5
        choices.append((score, centers[index] / scale))
    return max(choices, key=lambda item: item[0]) if choices else None


def training_views(dataset: Path, destination: Path, enabled=True):
    """Keep full views and add one focused crop per positive TRAINING image.

    The immutable snapshot and its validation images are never modified.
    Every crop keeps the annotated ball and transforms its box coordinates.
    """
    import cv2
    import numpy as np

    originals = sorted((dataset / "images/train").glob("*"))
    originals = [path for path in originals if path.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    images, labels = destination / "images/train_crops", destination / "labels/train_crops"
    images.mkdir(parents=True, exist_ok=False)
    labels.mkdir(parents=True, exist_ok=False)
    manifest = [str(path.resolve()) for path in originals]
    rng = np.random.default_rng(42)
    crop_count = blur_count = negative_count = 0
    negative_candidates = []
    if enabled:
        for path in originals:
            label = dataset / "labels/train" / (path.stem + ".txt")
            lines = label.read_text(encoding="utf-8").strip().splitlines()
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Could not decode training frame: {path}")
            if not lines:
                lookalike = _bright_negative_patch(image)
                if lookalike is not None:
                    negative_candidates.append((lookalike[0], path, lookalike[1]))
                continue
            height, width = image.shape[:2]
            boxes = []
            for line in lines:
                cls, x, y, w, h = map(float, line.split())
                boxes.append((int(cls), (x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height))
            _, x1, y1, x2, y2 = boxes[0]
            side = min(width, height, max(320, min(768, round(max(x2-x1, y2-y1)*18))))
            cx, cy = (x1+x2)/2, (y1+y2)/2
            left = max(0, min(width-side, round(cx-side/2+rng.uniform(-.15,.15)*side)))
            top = max(0, min(height-side, round(cy-side/2+rng.uniform(-.15,.15)*side)))
            # Keep complete boxes only; a partially cut second ball would
            # otherwise become an unlabelled positive in the cropped image.
            intersecting = [b for b in boxes if b[3]>left and b[1]<left+side and b[4]>top and b[2]<top+side]
            if any(not (left<=b[1]<b[3]<=left+side and top<=b[2]<b[4]<=top+side) for b in intersecting):
                continue
            crop = image[top:top+side, left:left+side].copy()
            if crop_count % 2 == 0:
                kernel = np.zeros((3,3), dtype=np.float32)
                kernel[1,:] = 1/3
                crop = cv2.filter2D(crop, -1, kernel)
                blur_count += 1
            target = images / (path.stem + "_focus.jpg")
            if not cv2.imwrite(str(target), crop, [cv2.IMWRITE_JPEG_QUALITY, 96]):
                raise ValueError(f"Could not save training crop: {target}")
            normalized = [f"{cls} {((a+c)/2-left)/side:.8f} {((b+d)/2-top)/side:.8f} {(c-a)/side:.8f} {(d-b)/side:.8f}\n"
                          for cls,a,b,c,d in intersecting]
            (labels / target.with_suffix(".txt").name).write_text("".join(normalized), encoding="utf-8")
            manifest.append(str(target.resolve()))
            crop_count += 1
        # One negative crop can otherwise dominate a tiny positive set. Keep
        # this bounded and use only frames explicitly labelled ball-absent.
        for _, path, center in sorted(negative_candidates, key=lambda item: item[0], reverse=True)[:max(0, (crop_count+1)//2)]:
            image = cv2.imread(str(path))
            height, width = image.shape[:2]
            side = min(width, height, 384)
            left = max(0, min(width-side, round(center[0]-side/2)))
            top = max(0, min(height-side, round(center[1]-side/2)))
            target = images / (path.stem + "_hardneg.jpg")
            if not cv2.imwrite(str(target), image[top:top+side, left:left+side], [cv2.IMWRITE_JPEG_QUALITY, 96]):
                raise ValueError(f"Could not save hard-negative crop: {target}")
            (labels / target.with_suffix(".txt").name).write_text("", encoding="utf-8")
            manifest.append(str(target.resolve()))
            negative_count += 1
    path = destination / "train.txt"
    path.write_text("\n".join(manifest)+"\n", encoding="utf-8")
    info = {"original_train_frames": len(originals), "focused_crops": crop_count,
            "mild_blur_crops": blur_count, "focused_hard_negatives": negative_count,
            "validation_augmented": False}
    (destination / "views.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return path, info


def train(dataset: Path, weights: str, output: Path, device="cpu", epochs=20, imgsz=960,
          small_ball_crops=True, lr0=.0005):
    import torch
    import yaml
    from ultralytics import YOLO

    dataset = dataset.resolve()
    if not 0 < lr0 <= .01:
        raise ValueError('Choose a positive learning rate at or below 0.01')
    split = json.loads((dataset / "split.json").read_text(encoding="utf-8"))
    if not split.get("ready"):
        raise ValueError("Need separate training and validation ball examples. " + split["message"])
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing run: {output}")
    training_sources, training_groups = checkpoint_lineage(dataset, weights)
    if str(device) != 'cpu' and not torch.cuda.is_available():
        raise ValueError('CUDA GPU requested but unavailable. GPU training has not started.')
    model = YOLO(weights)
    class_name = ball_class_name(model.names)
    starting_hash = hashlib.sha256(Path(weights).read_bytes()).hexdigest()
    starting_sidecar = Path(weights).with_suffix('.training.json')
    starting_lineage = json.loads(starting_sidecar.read_text(encoding='utf-8')) if starting_sidecar.is_file() else {}
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest, views = training_views(dataset, output.parent / (output.name + "_inputs"), small_ball_crops)
    configuration = output.parent / (output.name + "_data.yaml")
    configuration.write_text(yaml.safe_dump({"path": str(dataset), "train": str(manifest.resolve()),
                                            "val": "images/val", "names": {0: class_name}}), encoding="utf-8")
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    print(split["message"], flush=True)
    print(f"Training {split['train']} frames; validation {split['val']}. Device: {device}", flush=True)
    print(f"Added {views['focused_crops']} small-ball crops ({views['mild_blur_crops']} mildly blurred). Validation uses original images only.", flush=True)
    print(f'Class 0 = {class_name}; preserve the matching pretrained classifier row.', flush=True)
    model.train(data=str(configuration), epochs=epochs, imgsz=imgsz, batch=2 if device == "cpu" else 4,
                device=device, workers=0, cache=False, project=str(output.parent.resolve()), name=output.name,
                exist_ok=False, optimizer="AdamW", lr0=lr0,
                warmup_bias_lr=0.0 if lr0 < .0005 else .1,
                patience=10, seed=42, save_period=5,
                hsv_h=.005, hsv_s=.25, hsv_v=.3, mosaic=.2, scale=.2, fliplr=.5, flipud=0,
                mixup=0, close_mosaic=5, plots=True)
    (output / "annotation_snapshot.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    (output / "weights/best.training.json").write_text(json.dumps({
        "starting_weights": str(weights), "training_source_keys": training_sources,
        "starting_checkpoint_sha256": starting_hash, "class_name": class_name,
        "training_groups": training_groups,
        "validation_mode": split.get("mode", "unspecified"),
        "pilot_only": split.get("mode") == "temporal_pilot",
        "promotion_allowed": False,
        "training_views": views, "learning_rate": lr0,
        "starting_lineage": starting_lineage}, indent=2), encoding="utf-8")
    print(f"Candidate saved: {output / 'weights/best.pt'}", flush=True)
    print("Evaluate on untouched clips before replacing the current detector.", flush=True)


def train_public_stage(public_dataset: Path, turf_snapshot: Path, weights: str, output: Path,
                       device='0', epochs=12, imgsz=960, lr0=.0005):
    """Train on cleaned public positives, validating only on held-out turf frames."""
    import torch
    import yaml
    from ultralytics import YOLO

    public_dataset, turf_snapshot = public_dataset.resolve(), turf_snapshot.resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite an existing run: {output}')
    if not 0 < lr0 <= .01 or imgsz < 32 or imgsz % 32:
        raise ValueError('Use a positive learning rate and an image size divisible by 32')
    if str(device) != 'cpu' and not torch.cuda.is_available():
        raise ValueError('CUDA GPU requested but unavailable. Stage 1 has not started.')
    manifest = json.loads((public_dataset / 'public_manifest.json').read_text(encoding='utf-8'))
    if manifest.get('training_class_name') != 'sports ball' or manifest['counts']['kept_images'] < 1:
        raise ValueError('A nonempty, audited sports-ball public training split is required')
    if not manifest.get('source_license') or manifest['source_license'].startswith('User must verify'):
        raise ValueError('Record the public dataset license or permission before training')
    split = json.loads((turf_snapshot / 'split.json').read_text(encoding='utf-8'))
    if not split.get('ready') or split.get('mode') != 'locked_source_groups':
        raise ValueError('Turf validation must use a frozen recording-grouped split')
    validation = turf_snapshot / 'images/val'
    if not validation.is_dir() or not list(validation.iterdir()):
        raise ValueError('No turf validation images found')
    # Exact duplicate images cannot be treated as held-out turf validation.
    public_hashes = {item['source_sha256'] for item in manifest['images']}
    if public_hashes & {hashlib.sha256(path.read_bytes()).hexdigest() for path in validation.iterdir() if path.is_file()}:
        raise ValueError('Public training images overlap turf validation images')
    checkpoint_sources(turf_snapshot, weights)
    model = YOLO(weights)
    if ball_class_name(model.names) != 'sports ball':
        raise ValueError('Stage 1 must start from the COCO sports-ball classifier')
    output.parent.mkdir(parents=True, exist_ok=True)
    config = output.parent / (output.name + '_data.yaml')
    config.write_text(yaml.safe_dump({'path': str(turf_snapshot),
        'train': str((public_dataset / 'images/train').resolve()),
        'val': str(validation.resolve()), 'names': {0: 'sports ball'}}), encoding='utf-8')
    model.train(data=str(config), epochs=epochs, imgsz=imgsz, batch=4, device=device,
                workers=0, cache=False, project=str(output.parent.resolve()), name=output.name,
                exist_ok=False, optimizer='AdamW', lr0=lr0, patience=8, seed=42,
                save_period=5, hsv_h=.005, hsv_s=.25, hsv_v=.3, mosaic=.2,
                scale=.2, fliplr=.5, flipud=0, mixup=0, close_mosaic=5, plots=True)
    if not (output / 'weights/best.pt').is_file():
        raise ValueError('Stage 1 did not save a best checkpoint')
    sidecar = {'stage': 'public_cricket_pretrain', 'starting_weights': str(weights),
               'starting_checkpoint_sha256': hashlib.sha256(Path(weights).read_bytes()).hexdigest(),
               'public_dataset_fingerprint': manifest['fingerprint_sha256'],
               'public_source_name': manifest['source_name'],
               'public_counts': manifest['counts'], 'validation_snapshot': turf_snapshot.name,
               'training_source_keys': [], 'training_groups': [], 'class_name': 'sports ball',
               'learning_rate': lr0}
    (output / 'weights/best.training.json').write_text(json.dumps(sidecar, indent=2), encoding='utf-8')
    return output / 'weights/best.pt'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--weights", default="yolo26s.pt")
    parser.add_argument("--output", type=Path, default=Path("results/ball_training") / ("lime_" + uuid4().hex[:12]))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--no-small-ball-crops", action="store_true", help="Disable focused training crops for a controlled comparison")
    parser.add_argument("--lr0", type=float, default=.0005)
    args = parser.parse_args()
    if not 1 <= args.epochs <= 1000 or args.imgsz < 32 or args.imgsz % 32:
        parser.error("Use 1–1000 epochs and an image size divisible by 32")
    train(args.dataset, args.weights, args.output, args.device, args.epochs, args.imgsz,
          small_ball_crops=not args.no_small_ball_crops, lr0=args.lr0)


if __name__ == "__main__":
    main()
