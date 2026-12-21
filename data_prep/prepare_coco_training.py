"""Prepare a fingerprinted Kaggle experiment from COCO weights and frozen labels.

This command validates and packages inputs. It never starts training or replaces
the application's detector.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import inspect
import json
from pathlib import Path
import shutil
import sys
import textwrap
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def counts(rows):
    return {role: {'frames': sum(r['split'] == role for r in rows),
                   'ball': sum(r['split'] == role and r['kind'] == 'ball' for r in rows),
                   'absent': sum(r['split'] == role and r['kind'] == 'no_ball' for r in rows)}
            for role in ('train', 'val')}


def verify_export(dataset, expected_protocol_sha256):
    """Portable notebook guard: check every input before importing training code."""
    dataset = Path(dataset).resolve()
    protocol_bytes = (dataset / 'training_package.json').read_bytes()
    if hashlib.sha256(protocol_bytes).hexdigest() != expected_protocol_sha256:
        raise ValueError('Wrong training package. Attach the ZIP supplied with this notebook.')
    protocol = json.loads(protocol_bytes)
    for name, expected in protocol['files'].items():
        path = (dataset / name).resolve()
        if not path.is_relative_to(dataset) or not path.is_file():
            raise ValueError('Missing or unsafe package input: ' + name)
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != expected:
            raise ValueError('Input fingerprint mismatch: ' + name)
    rows = [json.loads(line) for line in (dataset / 'annotations.jsonl').read_text().splitlines()]
    split = json.loads((dataset / 'split.json').read_text())
    if not split.get('ready') or split['mode'] != 'locked_source_groups':
        raise ValueError('A ready, fixed recording split is required')
    if any(r['split'] not in ('train', 'val') for r in rows):
        raise ValueError('Reserved test/unassigned images cannot enter training inputs')
    actual_counts = {role: {'frames': sum(r['split'] == role for r in rows),
                            'ball': sum(r['split'] == role and r['kind'] == 'ball' for r in rows),
                            'absent': sum(r['split'] == role and r['kind'] == 'no_ball' for r in rows)}
                     for role in ('train', 'val')}
    if actual_counts != protocol['counts']:
        raise ValueError('Annotation counts changed')
    train = [r for r in rows if r['split'] == 'train']
    val = [r for r in rows if r['split'] == 'val']
    if {r['source_key'] for r in train} & {r['source_key'] for r in val}:
        raise ValueError('Training and validation share a source recording')
    if {r['group'] for r in train} & {r['group'] for r in val}:
        raise ValueError('Training and validation share a recording session')
    if any(not actual_counts[role]['ball'] for role in ('train', 'val')):
        raise ValueError('Both sets need visible-ball examples')
    print('VERIFIED TRAINING PACKAGE:', protocol.get('experiment', 'coco_round4'), actual_counts, flush=True)
    return protocol


def verify_coco_classifier_transfer(weights):
    """Verify actual YOLO26 classification weights survive 80-to-1 remapping."""
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel
    from data_prep.evaluate_annotation_candidate import inspect_checkpoint

    torch.set_num_threads(min(4, torch.get_num_threads()))
    inspect_checkpoint(weights)
    seed = YOLO(str(weights)).model
    if len(seed.names) != 80 or seed.names.get(32) != 'sports ball':
        raise ValueError('Use the original 80-class COCO YOLO26s base')
    target = DetectionModel(deepcopy(seed.yaml), ch=3, nc=1, verbose=False)
    target.names = {0: 'sports ball'}
    target.load(seed, verbose=False)
    checked = []
    for branch in ('cv3', 'one2one_cv3'):
        before = getattr(seed.model[-1], branch, ())
        after = getattr(target.model[-1], branch, ())
        for scale, (src, dst) in enumerate(zip(before, after)):
            for parameter in ('weight', 'bias'):
                if not torch.equal(getattr(dst[-1], parameter)[0], getattr(src[-1], parameter)[32]):
                    raise ValueError('Pretrained sports-ball classifier was not preserved')
                checked.append(f'{branch}.{scale}.{parameter}')
    if not checked:
        raise ValueError('No transferable ball classifier tensors found')
    return {'source_classes': 80, 'source_ball_class': 32, 'target_ball_class': 0,
            'target_name': 'sports ball', 'verified_classifier_tensors': checked}


def notebook(protocol_hash):
    """Build a complete GPU-only notebook, bound to this package's fingerprints."""
    template = json.loads((ROOT / 'data_prep/train_ball_on_kaggle.ipynb').read_text(encoding='utf-8'))
    loader = ''.join(template['cells'][3]['source'])
    loader = loader.replace('import json, shutil, zipfile', 'import json, shutil, zipfile, hashlib')
    loader += '\n' + inspect.getsource(verify_export)
    loader += f'\nEXPECTED_PROTOCOL_SHA256 = {protocol_hash!r}\n'
    loader += 'protocol = verify_export(dataset, EXPECTED_PROTOCOL_SHA256)\n'
    introduction = '''# COCO round 4: fine-tune our strongest tested base

This run starts from the included **original YOLO26s COCO weights**. It reuses
the frozen training labels and keeps Phoenix separate for validation. It saves
a separate candidate; your current app and earlier weights stay intact.

1. Import this notebook into a fresh **private** Kaggle notebook.
2. Upload the accompanying `ball_dataset_coco_round4.zip` as a **private input**.
   Attach only this dataset export; Kaggle may unpack it automatically.
3. Select the available GPU accelerator (T4 x2 if offered) and enable Internet.
4. Run all cells. Check **VERIFIED TRAINING PACKAGE** before training starts.
5. Download the complete result ZIP from Outputs. Then **Stop session** and
   wait for Session off to preserve your remaining GPU allocation.

The notebook checks CUDA, all input fingerprints, and the original COCO seed.
It uses GPU 0 only, requests no paid resources, and refuses CPU fallback.
Training requests 30 epochs at 960 input; early stopping can finish sooner.
Only the starting checkpoint and its matching classifier transfer change from
the previous recipe. Class 0 is named `sports ball` to retain COCO's pretrained
ball classifier. Labels remain one-class ball bounding boxes.

The final detector comparison uses identical settings and **no explicit color
filter**. It is a validation comparison, not proof of production tracking or
reliability on every ball color. Bring back the result ZIP for complete tracking
checks on the original source video before selecting a replacement.
'''
    training = '''import importlib.util
import torch
assert torch.cuda.is_available(), 'GPU unavailable. Training has not started.'
protocol = verify_export(dataset, EXPECTED_PROTOCOL_SHA256)
weights = dataset / 'base_yolo26s.pt'
spec = importlib.util.spec_from_file_location('coco_ball_training', dataset / 'train_ball_yolo26.py')
training = importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)
training.checkpoint_sources(dataset, str(weights))
EPOCHS = protocol['epochs']
IMAGE_SIZE = protocol['image_size']
output = Path('/kaggle/working/ball_runs') / ('coco_round4_' + uuid4().hex[:8])
print('Original COCO seed:', weights)
print('Seed SHA-256:', protocol['files']['base_yolo26s.pt'])
print('Training class name: sports ball; preserve pretrained class 32 as class 0.')
training.train(dataset, str(weights), output, device='0', epochs=EPOCHS, imgsz=IMAGE_SIZE)
shutil.copy2(dataset / 'training_package.json', output / 'training_package.json')
'''
    comparison = '''# Raw detections only: class IDs are normalized by the shared evaluator.
# Both models see exactly the same original validation images at 960 resolution.
import sys
sys.path.insert(0, str(dataset / 'evaluation'))
from data_prep.evaluate_annotation_candidate import evaluate
comparison_dir = output / 'matched_detector_comparison'
comparison_dir.mkdir(exist_ok=False)
records = [json.loads(line) for line in (dataset / 'annotations.jsonl').read_text().splitlines()]
validation = [r for r in records if r['split'] == 'val']
report = {'image_size': IMAGE_SIZE, 'primary_confidence': .10,
          'color_mode': 'any', 'validation_only': True, 'models': {},
          'note': 'Same resolution, confidence and frames. Raw boxes normalize COCO class 32 and fine-tuned class 0. Complete tracking on original source video remains a separate check.'}
try:
    for name, checkpoint in [('coco_base', weights), ('coco_round4', output / 'weights/best.pt')]:
        report['models'][name] = evaluate(checkpoint, validation, dataset, comparison_dir,
                                         name, device='0', image_size=IMAGE_SIZE, color_mode='any')
        (comparison_dir / 'comparison.json').write_text(json.dumps(report, indent=2))
        point = next(p for p in report['models'][name]['operating_points'] if p['confidence'] == .10)
        print(name, 'correct IoU50 boxes:', point['tp_iou50'], '/', point['positive_frames'],
              'other boxes:', point['fp_iou50'])
except Exception as error:
    (output / 'comparison_error.txt').write_text(repr(error))
    print('Comparison incomplete:', error, '\\nTraining weights are saved. Run the packaging cell and bring back the ZIP.')
'''
    packaging = '''assert (output / 'weights/best.pt').is_file(), 'No trained checkpoint saved. Inspect the training log.'
result_zip = Path(shutil.make_archive('/kaggle/working/ball_training_results_' + output.name, 'zip', output))
print('DOWNLOAD FROM OUTPUTS:', result_zip.name)
print('Bring back the complete ZIP, including weights, lineage and matched_detector_comparison.')
print('Then click power / Stop session and wait for Session off.')
'''
    def cell(kind, source):
        result = {'cell_type': kind, 'metadata': {}, 'source': textwrap.dedent(source)}
        if kind == 'code':
            result.update(execution_count=None, outputs=[])
        return result
    return {'nbformat': 4, 'nbformat_minor': 5,
            'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                         'language_info': {'name': 'python'}, 'ball_training_round': 4,
                         'training_protocol_sha256': protocol_hash},
            'cells': [cell('markdown', introduction), template['cells'][1], template['cells'][2],
                      cell('code', loader), cell('code', training), cell('code', comparison), cell('code', packaging)]}


def curriculum_notebook(protocol_hash):
    """Kaggle notebook: external public train -> frozen turf train, turf val only."""
    document = notebook(protocol_hash)
    def cell(kind, source):
        item = {'cell_type': kind, 'metadata': {}, 'source': textwrap.dedent(source)}
        if kind == 'code':
            item.update(execution_count=None, outputs=[])
        return item
    document['metadata']['ball_training_round'] = 'public_then_turf'
    document['cells'][0] = cell('markdown', '''# Two-stage cricket-ball curriculum (candidate only)

Attach the accompanying **private** `ball_dataset_curriculum.zip` and a separate
YOLO-format public cricket-ball dataset to this private Kaggle notebook. The
public dataset is NOT inside the package. Verify its license and ball class ID
on the dataset card before using it. Kaggle's GPU and Internet must be enabled.

Edit `PUBLIC_ROOT`, `PUBLIC_BALL_CLASS_ID` (if auto-detection is ambiguous),
`PUBLIC_SOURCE_NAME`, and `PUBLIC_LICENSE` in the next configuration cell.
Run cells in order. The notebook refuses CPU fallback and verifies all packaged
inputs before either training stage. Stage 1 trains only on cleaned public
TRAIN images; Stage 2 trains only on the frozen turf TRAIN snapshot, with
focused crops, mild blur and turf negatives. **Both stages validate only on
Phoenix turf frames.** No public image enters turf validation or the snapshot.

The final raw-detector comparison is diagnostic. A returned Stage 2 checkpoint
must later beat original COCO and round 4 under identical full-tracker settings
on measured coverage, false positives and ground-truth bounce localization,
including an independent recording, before anyone considers promotion. This
notebook never changes the app's active model. Download its complete result
ZIP and stop the Kaggle session after it finishes.
''')
    public = '''import importlib.util
from pathlib import Path

PUBLIC_ROOT = Path('/kaggle/input/REPLACE_WITH_PUBLIC_DATASET')
PUBLIC_BALL_CLASS_ID = None  # set integer from public data.yaml if not unambiguous
PUBLIC_SOURCE_NAME = 'public cricket-ball YOLO export'
PUBLIC_LICENSE = ''  # read the dataset card and enter its actual license/permission
assert PUBLIC_ROOT.is_dir(), 'Set PUBLIC_ROOT to the attached public YOLO dataset folder.'
assert PUBLIC_LICENSE.strip(), 'Check the public dataset license and record it before training.'
protocol = verify_export(dataset, EXPECTED_PROTOCOL_SHA256)
assert protocol['experiment'] == 'public_then_turf'
spec = importlib.util.spec_from_file_location('public_ball_dataset', dataset / 'public_ball_dataset.py')
public_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(public_module)
public_dataset = Path('/kaggle/working/public_ball_train')
public_manifest = public_module.prepare_public_ball_dataset(
    PUBLIC_ROOT, public_dataset, ball_class_id=PUBLIC_BALL_CLASS_ID,
    source_name=PUBLIC_SOURCE_NAME)
public_manifest['source_license'] = PUBLIC_LICENSE.strip()
(public_dataset / 'public_manifest.json').write_text(json.dumps(public_manifest, indent=2))
print('PUBLIC TRAIN AUDIT:', public_manifest['counts'])
print('TURF VALIDATION:', protocol['counts']['val'])
'''
    first = '''import importlib.util
import torch
assert torch.cuda.is_available(), 'GPU unavailable. Training has not started.'
protocol = verify_export(dataset, EXPECTED_PROTOCOL_SHA256)
spec = importlib.util.spec_from_file_location('curriculum_training', dataset / 'train_ball_yolo26.py')
training = importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)
stage1_output = Path('/kaggle/working/ball_runs') / ('public_' + uuid4().hex[:8])
stage1_weights = training.train_public_stage(
    public_dataset, dataset, str(dataset / 'base_yolo26s.pt'), stage1_output,
    device='0', epochs=protocol['curriculum']['stage1_epochs'],
    imgsz=protocol['image_size'], lr0=protocol['curriculum']['stage1_lr0'])
print('Stage 1 candidate:', stage1_weights)
'''
    second = '''assert stage1_weights.is_file(), 'Stage 1 best checkpoint is missing.'
protocol = verify_export(dataset, EXPECTED_PROTOCOL_SHA256)
stage2_output = Path('/kaggle/working/ball_runs') / ('turf_' + uuid4().hex[:8])
training.train(dataset, str(stage1_weights), stage2_output, device='0',
               epochs=protocol['curriculum']['stage2_epochs'],
               imgsz=protocol['image_size'], lr0=protocol['curriculum']['stage2_lr0'])
shutil.copy2(stage1_weights, stage2_output / 'stage1_best.pt')
shutil.copy2(stage1_weights.with_suffix('.training.json'), stage2_output / 'stage1_best.training.json')
shutil.copy2(dataset / 'training_package.json', stage2_output / 'training_package.json')
shutil.copy2(public_dataset / 'public_manifest.json', stage2_output / 'public_manifest.json')
print('Stage 2 candidate:', stage2_output / 'weights/best.pt')
'''
    comparison = '''# Same original Phoenix images, 960 input, confidence .10, no hue gate.
# This is raw detection only, NOT the complete tracker or bounce evaluation.
import sys
sys.path.insert(0, str(dataset / 'evaluation'))
from data_prep.evaluate_annotation_candidate import evaluate
comparison_dir = stage2_output / 'matched_detector_comparison'
comparison_dir.mkdir(exist_ok=False)
records = [json.loads(line) for line in (dataset / 'annotations.jsonl').read_text().splitlines()]
validation = [r for r in records if r['split'] == 'val']
report = {'image_size': protocol['image_size'], 'confidence': .10,
          'validation_only': True, 'color_mode': 'any', 'models': {},
          'promotion_allowed': False,
          'note': 'Full tracking and independently labeled bounce contacts are required before promotion.'}
for name, checkpoint in [('coco_base', dataset / 'base_yolo26s.pt'),
                         ('coco_round4', dataset / 'round4_reference.pt'),
                         ('public_stage1', stage1_weights),
                         ('turf_stage2', stage2_output / 'weights/best.pt')]:
    try:
        report['models'][name] = evaluate(checkpoint, validation, dataset,
            comparison_dir, name, device='0', image_size=protocol['image_size'], color_mode='any')
    except Exception as error:
        report.setdefault('errors', {})[name] = repr(error)
        print(name, 'comparison incomplete:', error)
    (comparison_dir / 'comparison.json').write_text(json.dumps(report, indent=2))
'''
    packaging = '''assert (stage2_output / 'weights/best.pt').is_file(), 'No Stage 2 checkpoint saved.'
result_zip = Path(shutil.make_archive('/kaggle/working/ball_training_results_' +
    stage2_output.name, 'zip', stage2_output))
print('DOWNLOAD FROM OUTPUTS:', result_zip.name)
print('Candidate only. Return this full ZIP for matched full-tracker and bounce evaluation.')
print('Stop the GPU session after the download completes.')
'''
    document['cells'] = document['cells'][:4] + [cell('code', source) for source in
        (public, first, second, comparison, packaging)]
    return document


def prepare(snapshot, weights, output, epochs=30, image_size=960, *, curriculum=False,
            round4_weights=None, stage1_epochs=12, stage2_lr0=.0001):
    snapshot, weights, output = Path(snapshot).resolve(), Path(weights).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Choose a new output directory; existing packages are preserved')
    rows = [json.loads(line) for line in (snapshot / 'annotations.jsonl').read_text().splitlines()]
    split = json.loads((snapshot / 'split.json').read_text())
    if not split.get('ready') or split['mode'] != 'locked_source_groups':
        raise ValueError('A ready frozen recording split is required')
    if len(rows) != sum(split[role] for role in ('train', 'val')):
        raise ValueError('Reserved examples must be excluded before packaging')
    transfer = verify_coco_classifier_transfer(weights)
    if curriculum:
        from data_prep.evaluate_annotation_candidate import inspect_checkpoint
        if round4_weights is None or not Path(round4_weights).is_file():
            raise ValueError('A verified round 4 reference checkpoint is required for the curriculum comparison')
        round4_weights = Path(round4_weights).resolve()
        reference = inspect_checkpoint(round4_weights)
        if reference['names'] != {0: 'sports ball'}:
            raise ValueError('Round 4 reference must be a one-class sports-ball checkpoint')
        if not 1 <= stage1_epochs <= 1000 or not 0 < stage2_lr0 < .0005:
            raise ValueError('Use 1-1000 Stage 1 epochs and a Stage 2 rate below 0.0005')
    from data_prep.train_ball_yolo26 import checkpoint_sources, checkpoint_groups
    checkpoint_sources(snapshot, str(weights))
    output.mkdir(parents=True)
    dataset = output / 'ball_dataset'
    dataset.mkdir()
    for name in ('annotations.jsonl', 'split.json', 'split_plan.json'):
        shutil.copy2(snapshot / name, dataset / name)
    for row in rows:
        if row['split'] not in ('train', 'val'):
            raise ValueError('Only train and validation examples may be packaged')
        for name in ('image', 'label'):
            source = (snapshot / row[name]).resolve()
            target = (dataset / row[name]).resolve()
            if not source.is_relative_to(snapshot) or not target.is_relative_to(dataset):
                raise ValueError('Unsafe annotation path')
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    shutil.copy2(weights, dataset / 'base_yolo26s.pt')
    (dataset / 'base_yolo26s.training.json').write_text(json.dumps({
        'pretraining_dataset': 'COCO', 'training_source_keys': [], 'training_groups': [],
        'checkpoint_sha256': digest(weights)}, indent=2))
    shutil.copy2(ROOT / 'data_prep/train_ball_yolo26.py', dataset / 'train_ball_yolo26.py')
    if curriculum:
        shutil.copy2(ROOT / 'data_prep/public_ball_dataset.py', dataset / 'public_ball_dataset.py')
        shutil.copy2(round4_weights, dataset / 'round4_reference.pt')
    evaluation_files = ['data_prep/evaluate_annotation_candidate.py', 'umpire/__init__.py',
                        'umpire/ball_appearance.py', 'umpire/detector.py']
    for name in evaluation_files:
        target = dataset / 'evaluation' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    (dataset / 'evaluation/data_prep/__init__.py').write_text('')
    protocol = {'experiment': 'public_then_turf' if curriculum else 'coco_round4',
                'snapshot_id': snapshot.name, 'counts': counts(rows),
                'epochs': epochs, 'image_size': image_size, 'class_name': 'sports ball',
                'starting_checkpoint': 'base_yolo26s.pt', 'classifier_transfer': transfer,
                'training_sources': checkpoint_sources(snapshot, str(weights)),
                'training_groups': checkpoint_groups(snapshot, str(weights)),
                'comparison': {'color_mode': 'any', 'confidence': .10, 'image_size': image_size},
                'files': {p.relative_to(dataset).as_posix(): digest(p) for p in sorted(dataset.rglob('*')) if p.is_file()}}
    if curriculum:
        protocol['curriculum'] = {'stage1_epochs': stage1_epochs, 'stage1_lr0': .0005,
            'stage2_epochs': epochs, 'stage2_lr0': stage2_lr0,
            'public_dataset': 'separate Kaggle input, TRAIN split only',
            'validation_dataset': 'frozen turf val only',
            'round4_reference_sha256': digest(round4_weights), 'promotion_allowed': False}
    protocol_path = dataset / 'training_package.json'
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    protocol_hash = digest(protocol_path)
    verify_export(dataset, protocol_hash)
    document = curriculum_notebook(protocol_hash) if curriculum else notebook(protocol_hash)
    notebook_path = output / ('train_ball_curriculum.ipynb' if curriculum else 'train_coco_ball_round4.ipynb')
    notebook_path.write_text(json.dumps(document, indent=2), encoding='utf-8')
    shutil.copy2(notebook_path, dataset / notebook_path.name)
    archive_path = output / ('ball_dataset_curriculum.zip' if curriculum else 'ball_dataset_coco_round4.zip')
    with zipfile.ZipFile(archive_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for path in sorted(dataset.rglob('*')):
            if path.is_file():
                archive.write(path, 'ball_dataset/' + path.relative_to(dataset).as_posix())
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise ValueError('ZIP integrity check failed')
    report = {**{k: v for k, v in protocol.items() if k != 'files'},
              'protocol_sha256': protocol_hash, 'dataset_zip': str(archive_path),
              'archive_sha256': digest(archive_path), 'notebook': str(notebook_path),
              'archive_mb': round(archive_path.stat().st_size / 1024**2, 1),
              'gpu_training_executed': False, 'current_tracker_replaced': False,
              'public_dataset_included': False if curriculum else None}
    (output / 'verified_manifest.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('snapshot', 'weights', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--curriculum', action='store_true', help='Create a two-stage public-then-turf Kaggle package')
    parser.add_argument('--round4-weights', type=Path, help='Required reference checkpoint for curriculum comparison')
    parser.add_argument('--stage1-epochs', type=int, default=12)
    parser.add_argument('--stage2-lr0', type=float, default=.0001)
    args = parser.parse_args()
    if not 1 <= args.epochs <= 1000 or args.imgsz < 32 or args.imgsz % 32:
        parser.error('Use 1-1000 epochs and an image size divisible by 32')
    print(json.dumps(prepare(args.snapshot, args.weights, args.output, args.epochs, args.imgsz,
        curriculum=args.curriculum, round4_weights=args.round4_weights,
        stage1_epochs=args.stage1_epochs, stage2_lr0=args.stage2_lr0), indent=2))


if __name__ == '__main__':
    main()
