"""Cache low-confidence Phoenix ball detections and compare offline operating points.

Experimental only: this script never changes application weights or settings.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from data_prep.evaluate_annotation_candidate import inspect_checkpoint


def overlap(box, target):
    if target is None:
        return 0.0
    x1, y1, x2, y2 = box
    a, b, c, d = target
    area = max(0, x2 - x1) * max(0, y2 - y1)
    other = max(0, c - a) * max(0, d - b)
    intersection = max(0, min(x2, c) - max(x1, a)) * max(0, min(y2, d) - max(y1, b))
    return intersection / max(1e-9, area + other - intersection)


def center_error(box, target):
    if target is None:
        return None
    return math.hypot((box[0] + box[2] - target[0] - target[2]) / 2,
                      (box[1] + box[3] - target[1] - target[3]) / 2)


def center_hit(box, target):
    if target is None:
        return False
    a, b, c, d = target
    x, y = (box[0]+box[2])/2, (box[1]+box[3])/2
    return a-4 <= x <= c+4 and b-4 <= y <= d+4


def cache(source, snapshot, models, output, imgsz):
    labels = [json.loads(line) for line in (snapshot / 'annotations.jsonl').read_text().splitlines()]
    labels = {r['frame']: r for r in labels if r['split'] == 'val'}
    if len({r['source_key'] for r in labels.values()}) != 1:
        raise ValueError('Expected one validation source')
    expected = next(iter(labels.values()))['source_key']
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
        raise ValueError('Video hash differs from frozen validation labels')
    output.mkdir(parents=True, exist_ok=False)
    start, end = min(labels), max(labels)
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError('Cannot open source video')
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    loaded = {}
    for name, path in models.items():
        inspect_checkpoint(path)
        model = YOLO(str(path))
        classes = [int(k) for k, v in model.names.items() if str(v).lower() in ('sports ball', 'ball')]
        if not classes:
            raise ValueError(f'{name} has no ball class')
        loaded[name] = model, classes
    metadata = {'video_sha256': expected, 'snapshot': str(snapshot), 'start': start, 'end_inclusive': end,
                'fps': fps, 'imgsz': imgsz, 'confidence_floor': .01, 'nms_iou': .7,
                'models': {k: {'path': str(v), 'sha256': hashlib.sha256(v.read_bytes()).hexdigest()}
                           for k, v in models.items()},
                'note': 'These are post-NMS predictions. NMS settings cannot be changed offline.'}
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    try:
        with (output / 'detections.jsonl').open('w') as stream:
            for frame in range(start, end + 1):
                ok, image = cap.read()
                if not ok:
                    raise ValueError(f'Failed to decode frame {frame}')
                row = labels.get(frame)
                if row is None:
                    raise ValueError(f'Unlabeled frame {frame} inside validation interval')
                record = {'frame': frame, 'time_s': frame / fps, 'target': row['box_px'], 'models': {}}
                for name, (model, classes) in loaded.items():
                    tick = time.perf_counter()
                    pred = model.predict(image, imgsz=imgsz, conf=.01, iou=.7,
                                         max_det=100, classes=classes, device='cpu', verbose=False)[0]
                    boxes = []
                    for item in pred.boxes:
                        box = [float(x) for x in item.xyxy[0].tolist()]
                        boxes.append({'box': box, 'confidence': float(item.conf[0]),
                                      'iou': overlap(box, row['box_px']),
                                      'center_error_px': center_error(box, row['box_px'])})
                    record['models'][name] = {'detections': boxes,
                                              'inference_seconds': time.perf_counter() - tick}
                stream.write(json.dumps(record) + '\n')
                if (frame - start + 1) % 20 == 0:
                    print('cached', frame - start + 1, '/', end - start + 1, flush=True)
    finally:
        cap.release()
    return output / 'detections.jsonl'


def analyze(cache_path, output, traces=None):
    rows = [json.loads(line) for line in cache_path.read_text().splitlines()]
    traces = traces or {}
    traced = {name: {r['frame']: r for r in map(json.loads, path.read_text().splitlines())}
              for name, path in traces.items()}
    thresholds = [.03, .05, .075, .10, .125, .15, .20, .25, .30]
    model_names = list(rows[0]['models'])
    cases = [(name, threshold) for name in model_names for threshold in thresholds]
    cases += [('union', threshold) for threshold in thresholds]
    cases += [('coco_fallback', threshold) for threshold in thresholds]
    with (output / 'threshold_results.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['method','confidence','tp','fp','fn','precision','recall',
                                                     'f1','center_coverage_frames','negative_frames_with_detections',
                                                     'mean_correct_center_error_px','mean_inference_seconds_per_frame'])
        writer.writeheader()
        for name, threshold in cases:
            tp = fp = fn = coverage = negative_hits = 0
            errors = []
            elapsed = 0.0
            for row in rows:
                by_model = {key: [d for d in value['detections'] if d['confidence'] >= threshold]
                            for key, value in row['models'].items()}
                if name == 'union':
                    selected = [d for items in by_model.values() for d in items]
                    elapsed += sum(v['inference_seconds'] for v in row['models'].values())
                elif name == 'coco_fallback':
                    selected = by_model['coco'] or by_model['stage2']
                    elapsed += sum(v['inference_seconds'] for v in row['models'].values())
                else:
                    selected = by_model[name]
                    elapsed += row['models'][name]['inference_seconds']
                # Merge duplicate cross-model boxes; scores are not compared across models.
                unique = []
                for d in sorted(selected, key=lambda item: item['confidence'], reverse=True):
                    if not any(overlap(d['box'], old['box']) >= .5 for old in unique):
                        unique.append(d)
                hits = [d for d in unique if d['iou'] >= .5]
                if row['target'] is not None:
                    if hits:
                        tp += 1
                        errors.append(min(d['center_error_px'] for d in hits))
                    else:
                        fn += 1
                    a, b, c, d = row['target']
                    coverage += any(a-4 <= (v['box'][0]+v['box'][2])/2 <= c+4 and
                                    b-4 <= (v['box'][1]+v['box'][3])/2 <= d+4 for v in unique)
                    fp += len(unique) - bool(hits)
                else:
                    fp += len(unique)
                    negative_hits += bool(unique)
            precision = tp / max(1, tp+fp)
            recall = tp / max(1, tp+fn)
            writer.writerow({'method':name,'confidence':threshold,'tp':tp,'fp':fp,'fn':fn,
                             'precision':round(precision,4),'recall':round(recall,4),
                             'f1':round(2*precision*recall/max(1e-9,precision+recall),4),
                             'center_coverage_frames':coverage,
                             'negative_frames_with_detections':negative_hits,
                             'mean_correct_center_error_px':round(sum(errors)/len(errors),2) if errors else '',
                             'mean_inference_seconds_per_frame':round(elapsed/len(rows),4)})
    with (output / 'frame_failures.csv').open('w', newline='') as stream:
        fields = ['frame','time_s','ball_visible','target','target_center','model','best_confidence','best_iou',
                  'best_center_error_px','correct_candidate_present_at_010','tracker_primary_box',
                  'tracker_primary_iou','failure_class','motion_phase']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            for name, value in row['models'].items():
                items = value['detections']
                best = max(items, key=lambda d:d['iou'], default=None)
                candidate = any(d['confidence'] >= .10 and center_hit(d['box'],row['target']) for d in items)
                trace = traced.get(name, {}).get(row['frame'], {})
                primary = trace.get('primary_path_id')
                observations = [o for o in trace.get('observations', []) if o.get('path_id', o.get('id')) == primary]
                selected = max(observations, key=lambda o:o['confidence'], default=None)
                observed_hit = selected is not None and center_hit(selected['box'],row['target'])
                if row['target'] is None:
                    reason = 'no_ball_visible'
                elif observed_hit:
                    reason = 'correct_observation'
                elif not items:
                    reason = 'no_raw_candidate'
                elif not candidate:
                    reason = 'no_correct_candidate_at_010'
                elif not trace.get('detections'):
                    reason = 'raw_candidate_not_in_tracker_search'
                elif not observations:
                    reason = 'filtered_unconfirmed_or_unassociated'
                else:
                    reason = 'wrong_primary_association'
                writer.writerow({'frame':row['frame'],'time_s':round(row['time_s'],4),
                                 'ball_visible':row['target'] is not None,'target':json.dumps(row['target']),
                                 'target_center':json.dumps([(row['target'][0]+row['target'][2])/2,
                                                             (row['target'][1]+row['target'][3])/2]) if row['target'] else '',
                                 'model':name,'best_confidence':round(best['confidence'],4) if best else '',
                                 'best_iou':round(best['iou'],4) if best else '',
                                 'best_center_error_px':round(best['center_error_px'],2) if best and best['center_error_px'] is not None else '',
                                 'correct_candidate_present_at_010':candidate,
                                 'tracker_primary_box':json.dumps(selected['box']) if selected else '',
                                 'tracker_primary_iou':round(overlap(selected['box'],row['target']),4) if selected else '',
                                 'failure_class':reason,
                                 'motion_phase':'unlabeled'})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--snapshot',type=Path,required=True)
    parser.add_argument('--coco',type=Path,required=True)
    parser.add_argument('--stage2',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--imgsz',type=int,default=960)
    parser.add_argument('--coco-trace',type=Path)
    parser.add_argument('--stage2-trace',type=Path)
    parser.add_argument('--from-cache',action='store_true')
    args=parser.parse_args()
    path = args.output / 'detections.jsonl' if args.from_cache else cache(
        args.source,args.snapshot,{'coco':args.coco,'stage2':args.stage2},args.output,args.imgsz)
    traces = {name: path for name, path in [('coco',args.coco_trace),('stage2',args.stage2_trace)] if path}
    analyze(path,args.output,traces)


if __name__ == '__main__':
    main()
