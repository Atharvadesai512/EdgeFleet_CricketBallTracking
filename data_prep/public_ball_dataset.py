"""Make a separate, auditable one-class TRAIN split from a YOLO export.

No public images enter the immutable turf snapshot. Uncertain or malformed
images are dropped rather than becoming false negative examples.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil


IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
BALL_NAMES = {'ball', 'cricket ball', 'cricket_ball', 'sports ball', 'sports_ball'}


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _dataset_yaml(root):
    direct = root / 'data.yaml'
    found = [direct] if direct.is_file() else list(root.rglob('data.yaml'))
    if len(found) > 1:
        raise ValueError('Select the inner YOLO dataset folder containing one data.yaml')
    return found[0] if found else None


def _class_names_without_yaml(root):
    """Read the class list supplied with older LabelImg-style YOLO exports."""
    files = sorted(root.rglob('classes.txt'))
    if not files:
        raise ValueError('No data.yaml or classes.txt found; provide a YOLO class map before training')
    class_maps = {tuple(line.strip() for line in path.read_text(encoding='utf-8-sig').splitlines()
                        if line.strip()) for path in files}
    if len(class_maps) != 1 or not next(iter(class_maps)):
        raise ValueError('Conflicting or empty classes.txt files in public dataset')
    return list(next(iter(class_maps))), files


def _class_id(names, requested):
    if isinstance(names, list):
        classes = dict(enumerate(names))
    elif isinstance(names, dict):
        classes = {int(key): value for key, value in names.items()}
    else:
        raise ValueError('data.yaml needs a names list or mapping; inspect the dataset class IDs')
    if requested is None:
        matches = [key for key, name in classes.items() if str(name).strip().lower() in BALL_NAMES]
        if len(matches) != 1:
            raise ValueError('Could not identify exactly one ball class. Pass --ball-class-id after inspecting data.yaml')
        return matches[0], str(classes[matches[0]])
    if requested not in classes:
        raise ValueError(f'Ball class {requested} is not present in data.yaml names')
    return requested, str(classes[requested])


def _train_dir(root, yaml_path, config):
    train = config.get('train')
    if not isinstance(train, str) or train.startswith(('http:', 'https:')):
        raise ValueError('data.yaml train must name one local image directory')
    candidates = [(yaml_path.parent / train).resolve()]
    if config.get('path'):
        candidates.append((yaml_path.parent / str(config['path']) / train).resolve())
    paths = [path for path in candidates if path.is_dir() and path.is_relative_to(root)]
    if not paths:
        raise ValueError('Public training images must be inside the selected dataset root')
    path = paths[0]
    if 'images' not in path.parts:
        raise ValueError('Training directory must contain an images path component')
    return path


def _label_for(image):
    parts = list(image.parts)
    index = len(parts) - 1 - parts[::-1].index('images')
    parts[index] = 'labels'
    return Path(*parts).with_suffix('.txt')


def _ball_boxes(text, class_id, width, height, max_area):
    kept, ignored, bad = [], 0, 0
    for line in text.splitlines():
        fields = line.split()
        try:
            if len(fields) != 5:
                raise ValueError('Expected class, x, y, width, height')
            label = int(fields[0])
            if label != class_id:
                ignored += 1
                continue
            x, y, w, h = map(float, fields[1:])
            if (not all(map(math.isfinite, (x, y, w, h))) or w * width < 2 or h * height < 2
                    or w * h > max_area or min(x-w/2, y-h/2) < 0
                    or max(x+w/2, y+h/2) > 1 or w/h > 8 or h/w > 8):
                raise ValueError('Invalid or oversized ball box')
            kept.append(f'0 {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n')
        except (ValueError, ZeroDivisionError):
            bad += 1
    return kept, ignored, bad


def prepare_public_ball_dataset(source, output, ball_class_id=None, max_box_area=.15,
                                source_name='external YOLO dataset'):
    """Normalize only the public TRAIN split; validation remains turf footage."""
    import cv2
    import yaml

    root, output = Path(source).resolve(), Path(output).resolve()
    if not root.is_dir() or output.exists() or output.is_relative_to(root):
        raise ValueError('Use an existing public source and a new output directory outside it')
    if not 0 < max_box_area < 1:
        raise ValueError('max_box_area must be between zero and one')
    yaml_path = _dataset_yaml(root)
    if yaml_path is None:
        names, class_files = _class_names_without_yaml(root)
        class_id, class_name = _class_id(names, ball_class_id)
        candidates = [root / 'train/images', root / 'images/train']
        found = [path for path in candidates if path.is_dir()]
        if len(found) != 1:
            raise ValueError('Select the public dataset root containing exactly one train/images or images/train directory')
        train_dir = found[0]
        class_map = {'kind': 'classes.txt', 'files': {str(p.relative_to(root)): _sha(p) for p in class_files}}
    else:
        config = yaml.safe_load(yaml_path.read_text(encoding='utf-8'))
        if not isinstance(config, dict):
            raise ValueError('Invalid data.yaml')
        class_id, class_name = _class_id(config.get('names'), ball_class_id)
        train_dir = _train_dir(root, yaml_path, config)
        class_map = {'kind': 'data.yaml', 'file': str(yaml_path.relative_to(root)), 'sha256': _sha(yaml_path)}
    images = [p for p in sorted(train_dir.rglob('*')) if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
    if not images:
        raise ValueError('No public training images found')
    copied, counts = [], {'scanned_images': len(images), 'kept_images': 0, 'kept_ball_boxes': 0,
                          'ignored_nonball_boxes': 0, 'dropped_no_ball_label': 0,
                          'dropped_invalid_label_or_image': 0}
    output.mkdir(parents=True)
    image_out, label_out = output / 'images/train', output / 'labels/train'
    image_out.mkdir(parents=True)
    label_out.mkdir(parents=True)
    for image in images:
        if not image.resolve().is_relative_to(root):
            counts['dropped_invalid_label_or_image'] += 1
            continue
        label = _label_for(image)
        if not label.resolve().is_relative_to(root) or not label.is_file():
            counts['dropped_invalid_label_or_image'] += 1
            continue
        decoded = cv2.imread(str(image))
        if decoded is None:
            counts['dropped_invalid_label_or_image'] += 1
            continue
        boxes, ignored, bad = _ball_boxes(label.read_text(encoding='utf-8-sig'), class_id,
                                          decoded.shape[1], decoded.shape[0], max_box_area)
        counts['ignored_nonball_boxes'] += ignored
        # A malformed ball box could leave a real ball unlabelled in the image.
        if bad:
            counts['dropped_invalid_label_or_image'] += 1
            continue
        if not boxes:
            counts['dropped_no_ball_label'] += 1
            continue
        source_relative = image.relative_to(root).as_posix()
        token = hashlib.sha256(source_relative.encode('utf-8')).hexdigest()[:16]
        target = image_out / (token + image.suffix.lower())
        shutil.copy2(image, target)
        target_label = label_out / (token + '.txt')
        target_label.write_text(''.join(boxes), encoding='utf-8')
        copied.append({'source_image': source_relative, 'source_sha256': _sha(image),
                       'image': target.relative_to(output).as_posix(),
                       'label': target_label.relative_to(output).as_posix(),
                       'label_sha256': _sha(target_label), 'ball_boxes': len(boxes)})
        counts['kept_images'] += 1
        counts['kept_ball_boxes'] += len(boxes)
    if not copied:
        raise ValueError('No valid ball-labelled public training images remained after the audit')
    identity = hashlib.sha256(json.dumps(copied, sort_keys=True).encode('utf-8')).hexdigest()
    manifest = {'source_name': source_name, 'source_root': str(root), 'source_class_map': class_map,
                'source_ball_class_id': class_id, 'source_ball_class_name': class_name,
                'training_class_name': 'sports ball', 'max_box_area': max_box_area,
                'fingerprint_sha256': identity, 'counts': counts, 'images': copied,
                'validation_source': 'frozen turf recording-grouped snapshot only',
                'source_license': 'User must verify before training or redistribution'}
    (output / 'public_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ball-class-id', type=int)
    parser.add_argument('--max-box-area', type=float, default=.15)
    parser.add_argument('--source-name', default='external YOLO dataset')
    args = parser.parse_args()
    result = prepare_public_ball_dataset(args.source, args.output, args.ball_class_id,
                                         args.max_box_area, args.source_name)
    print(json.dumps({key: value for key, value in result.items() if key != 'images'}, indent=2))


if __name__ == '__main__':
    main()
