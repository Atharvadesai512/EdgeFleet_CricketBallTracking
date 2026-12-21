"""Compare complete trackers on one frozen validation interval, without training."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
from threading import Event

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_prep.evaluate_annotation_candidate import inspect_checkpoint
from umpire.ball_tracking import track_clip
from umpire.live import video_meta
from umpire.tracklet_linking import path_id, primary_path


def score_trace(rows, fitted, labels):
    """Score actual primary-path observations; estimates never count as detections."""
    correct, incorrect, missed = [], [], []
    by_frame = {r['frame']: r for r in rows}
    for frame in sorted(labels):
        row = by_frame.get(frame, {'observations': []})
        identity = primary_path(row)
        observed = [o for o in row['observations'] if path_id(o) == identity and
                    fitted.get((frame, identity), {}).get('kind') == 'smoothed_measurement']
        target = labels[frame]['box_px']
        hit = False
        if target is not None:
            a, b, c, d = target
            hit = any(a - 4 <= (o['box'][0] + o['box'][2]) / 2 <= c + 4 and
                      b - 4 <= (o['box'][1] + o['box'][3]) / 2 <= d + 4 for o in observed)
            (correct if hit else missed).append(frame)
        if observed and not hit:
            incorrect.append(frame)
    return {'correct_observed_frames': correct, 'incorrect_observed_frames': incorrect,
            'missed_positive_frames': missed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('snapshot', 'source', 'candidate', 'baseline', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--base', type=Path, help='Also check COCO at current app settings')
    parser.add_argument('--color-mode', choices=('lime', 'any'), default='lime')
    parser.add_argument('--only', choices=('friend', 'kaggle', 'coco'), help='Run one named tracker')
    parser.add_argument('--matched-imgsz', type=int, help='Use this resolution for every model')
    parser.add_argument('--matched-confidence', type=float, help='Use this confidence for every model')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a new output directory')
    records = [json.loads(line) for line in (args.snapshot / 'annotations.jsonl').read_text().splitlines()]
    validation = [r for r in records if r['split'] == 'val']
    sources = {r['source_key'] for r in validation}
    if len(sources) != 1:
        raise ValueError('This comparison requires exactly one validation recording')
    if hashlib.file_digest(args.source.open('rb'), 'sha256').hexdigest() not in sources:
        raise ValueError('Source video does not match the validation labels')
    train = [r for r in records if r['split'] == 'train']
    groups = {r.get('group', r['source_key']) for r in validation}
    if sources & {r['source_key'] for r in train} or groups & {r.get('group', r['source_key']) for r in train}:
        raise ValueError('Training and validation recordings must remain separate')
    models = [('friend', args.baseline, 960, .10), ('kaggle', args.candidate, 960, .10)]
    if args.base:
        models.append(('coco', args.base, 1280, .06))
    if args.matched_imgsz is not None and (args.matched_imgsz < 32 or args.matched_imgsz % 32):
        parser.error('--matched-imgsz must be a positive multiple of 32')
    if args.matched_confidence is not None and not 0 < args.matched_confidence < 1:
        parser.error('--matched-confidence must be between zero and one')
    models = [(name, weights, args.matched_imgsz or size,
               confidence if args.matched_confidence is None else args.matched_confidence)
              for name, weights, size, confidence in models]
    if args.only:
        models = [m for m in models if m[0] == args.only]
    if not models:
        raise ValueError('The selected tracker was not supplied')
    torch.set_num_threads(2)
    for name, weights, _, _ in models:
        inspect_checkpoint(weights)
        if name != 'coco':
            lineage = json.loads(weights.with_suffix('.training.json').read_text())
            if sources & set(lineage['training_source_keys']) or groups & set(lineage.get('training_groups', [])):
                raise ValueError('Checkpoint was trained on the validation footage')
    args.output.mkdir(parents=True)
    labels = {r['frame']: r for r in validation}
    start, end = min(labels), max(labels) + 1
    meta = video_meta(args.source)
    report = {'source': str(args.source), 'snapshot': str(args.snapshot), 'start_frame': start,
              'end_frame_exclusive': end, 'positive_frames': sum(r['box_px'] is not None for r in validation),
              'negative_frames': sum(r['box_px'] is None for r in validation),
              'color_mode': args.color_mode, 'models': {},
              'note': 'Validation only, not a final test. Correct observed centers lie within the saved ball box plus four source pixels. Estimated positions do not count. Read each model entry for actual resolution and confidence; matched overrides apply to every model.'}
    for name, weights, size, confidence in models:
        output = args.output / (name + '.mp4')

        def progress(done, total, candidates, stage='tracking'):
            if done % 25 == 0 or stage != 'tracking':
                print(name, stage, done, total, flush=True)

        stats = track_clip(args.source, start, end, weights, output, meta['fps'], size,
                           confidence, 'cpu', Event(), progress, color_mode=args.color_mode)
        rows = [json.loads(line) for line in output.with_suffix('.tracks.jsonl').read_text().splitlines()]
        fitted = {(r['frame'], r['id']): r for r in
                  map(json.loads, output.with_suffix('.trajectory.jsonl').read_text().splitlines())}
        result = score_trace(rows, fitted, labels)
        report['models'][name] = {**result, 'size': size, 'confidence': confidence,
                                  'checkpoint_sha256': hashlib.file_digest(weights.open('rb'), 'sha256').hexdigest(),
                                  'statistics': stats}
        (args.output / 'comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(name, 'correct:', len(result['correct_observed_frames']),
              'incorrect:', len(result['incorrect_observed_frames']), flush=True)
        gc.collect()


if __name__ == '__main__':
    main()
