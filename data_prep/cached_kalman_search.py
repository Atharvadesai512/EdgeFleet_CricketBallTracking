"""Experimental causal Kalman beam search on cached post-NMS detections.

Development-only trials: labels score completed runs, never select detections.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Hypothesis:
    state: np.ndarray
    covariance: np.ndarray
    score: float
    missed: int
    hits: int
    last_area: float
    observations: dict
    birth: int


def candidate_boxes(row, source, threshold, limit):
    names = ['coco', 'stage2'] if source == 'union' else [source]
    candidates = []
    for name in names:
        for item in row['models'][name]['detections']:
            if item['confidence'] >= threshold:
                candidates.append((name, item))
    candidates.sort(key=lambda pair: pair[1]['confidence'], reverse=True)
    return candidates[:limit]


def center(box):
    return np.array([(box[0]+box[2])/2, (box[1]+box[3])/2], dtype=float)


def area(box):
    return max(1., (box[2]-box[0])*(box[3]-box[1]))


def step(rows, config):
    beam = []
    causal = {}
    identity = np.eye(4)
    observation = np.array([[1.,0.,0.,0.],[0.,1.,0.,0.]])
    transition = np.array([[1.,0.,1.,0.],[0.,1.,0.,1.],[0.,0.,1.,0.],[0.,0.,0.,1.]])
    process = np.diag([.25,.25,1.,1.]) * config['process_noise']
    noise = np.eye(2) * config['measurement_noise']
    best = None
    for row in rows:
        frame = row['frame']
        candidates = candidate_boxes(row,config['source'],config['continue_conf'],config['max_candidates'])
        expanded = []
        for h in beam:
            prediction = transition @ h.state
            covariance = transition @ h.covariance @ transition.T + process
            innovation_cov = observation @ covariance @ observation.T + noise
            inverse = np.linalg.inv(innovation_cov)
            if h.missed < config['max_missed']:
                expanded.append(Hypothesis(prediction,covariance,h.score-.6,h.missed+1,
                                           h.hits,h.last_area,h.observations,h.birth))
            for name,item in candidates:
                box=item['box']
                residual=center(box)-observation@prediction
                distance=float(residual@inverse@residual)
                if distance > config['gate']:
                    continue
                ratio=abs(math.log(area(box)/h.last_area))
                if ratio > config['max_log_area_change']:
                    continue
                gain=covariance@observation.T@inverse
                updated=prediction+gain@residual
                updated_cov=(identity-gain@observation)@covariance
                confidence=item['confidence']
                score=h.score+1.2+config['confidence_weight']*confidence-distance/config['gate']-.2*ratio
                record={**h.observations,frame:{'box':box,'model':name,'confidence':confidence,
                                               'birth_frame':h.birth}}
                expanded.append(Hypothesis(updated,updated_cov,score,0,h.hits+1,area(box),record,h.birth))
        for name,item in candidates:
            if item['confidence'] < config['init_conf']:
                continue
            box=item['box']; point=center(box)
            state=np.array([point[0],point[1],0.,0.])
            covariance=np.diag([16.,16.,400.,400.])
            expanded.append(Hypothesis(state,covariance,-2+item['confidence'],0,1,area(box),
                                       {frame:{'box':box,'model':name,'confidence':item['confidence'],
                                               'birth_frame':frame}},frame))
        expanded.sort(key=lambda h:h.score,reverse=True)
        beam=expanded[:config['beam_width']]
        if beam and frame in beam[0].observations:
            causal[frame] = beam[0].observations[frame]
        if beam and (best is None or beam[0].score>best.score):
            best=beam[0]
    return causal, (best.observations if best else {})


def evaluate(rows, observations):
    correct=incorrect=positive=0
    errors=[]
    births=[]
    for row in rows:
        target=row['target']; item=observations.get(row['frame'])
        if target is not None:
            positive+=1
        if not item:
            continue
        box=item['box']
        births.append(item.get('birth_frame'))
        point=center(box)
        if target is None:
            incorrect+=1
        else:
            a,b,c,d=target
            error=float(np.linalg.norm(point-center(target)))
            if a-4<=point[0]<=c+4 and b-4<=point[1]<=d+4:
                correct+=1;errors.append(error)
            else:
                incorrect+=1
    return {'correct_observed':correct,'incorrect_observed':incorrect,
            'positive_frames':positive,'observed_frames':len(observations),
            'mean_correct_center_error_px':round(float(np.mean(errors)),2) if errors else None,
            'track_birth_switches':sum(a!=b for a,b in zip(births,births[1:]))}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--trials',type=int,default=60)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not 1<=args.trials<=200:
        raise ValueError('Use 1–200 bounded CPU trials')
    rows=[json.loads(line) for line in args.cache.read_text().splitlines()]
    rng=random.Random(args.seed)
    args.output.mkdir(parents=True)
    fields=['trial','selection_mode','source','init_conf','continue_conf','max_candidates','process_noise',
            'measurement_noise','gate','max_missed','max_log_area_change','beam_width',
            'confidence_weight','correct_observed','incorrect_observed','positive_frames',
            'observed_frames','mean_correct_center_error_px','track_birth_switches','runtime_s']
    with (args.output/'trials.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for trial in range(args.trials):
            config={'source':rng.choice(['coco','stage2','union']),
                    'init_conf':rng.choice([.1,.2,.3]),
                    'continue_conf':rng.choice([.01,.03,.05,.1]),
                    'max_candidates':rng.choice([3,5,10,20]),
                    'process_noise':rng.choice([.1,.25,.5,1,2,4,10]),
                    'measurement_noise':rng.choice([4,16,64]),
                    'gate':rng.choice([5.99,9.21,13.82]),
                    'max_missed':rng.choice([2,3,5,8,12]),
                    'max_log_area_change':rng.choice([.7,1.2,1.8]),
                    'beam_width':rng.choice([1,3,5,8]),
                    'confidence_weight':rng.choice([.25,.5,1.,2.])}
            start=time.perf_counter()
            causal,offline=step(rows,config)
            elapsed=round(time.perf_counter()-start,3)
            for mode,observed in [('causal',causal),('offline_beam',offline)]:
                writer.writerow({'trial':trial,'selection_mode':mode,**config,
                                 **evaluate(rows,observed),'runtime_s':elapsed})
    (args.output/'metadata.json').write_text(json.dumps({'cache':str(args.cache),'seed':args.seed,
        'trials':args.trials,'causal_selection_and_offline_beam_reported_separately':True,
        'prediction_counted_as_observed':False,
        'note':'Development-only cache; no focused ROI detections; no production promotion.'},indent=2))


if __name__=='__main__':
    main()
