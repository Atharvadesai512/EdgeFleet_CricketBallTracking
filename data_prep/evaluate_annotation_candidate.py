"""Compare ball checkpoints on the same frozen, source-separated annotation set.

Writes predictions and a report; never trains, changes weights, or promotes a model.
"""
from __future__ import annotations

import argparse
import gc
import importlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from umpire.ball_appearance import rejection_reason
from umpire.detector import Detection


def _load_checked_checkpoint(path, allow_training_namespace=False):
    """Restricted load; an explicit export may also read the known config container."""
    allowed=[]
    for name in torch.serialization.get_unsafe_globals_in_checkpoint(path):
        if allow_training_namespace and name=='ultralytics.utils.IterableSimpleNamespace':
            # Audited installed data container: SimpleNamespace with iteration/get.
            # No training callbacks or arbitrary functions are allowlisted.
            from ultralytics.utils import IterableSimpleNamespace
            allowed.append(IterableSimpleNamespace)
            continue
        if not (name.startswith(('torch.nn.modules.','ultralytics.nn.modules.')) or
                name=='ultralytics.nn.tasks.DetectionModel'):
            raise ValueError(f'Unsupported checkpoint global: {name}')
        module,symbol=name.rsplit('.',1)
        value=getattr(importlib.import_module(module),symbol)
        if not isinstance(value,type) or not issubclass(value,torch.nn.Module):
            raise ValueError(f'Checkpoint global is not an NN class: {name}')
        allowed.append(value)
    with torch.serialization.safe_globals(allowed):
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    return checkpoint


def _checked_model(checkpoint):
    model=checkpoint.get('ema') or checkpoint.get('model')
    if not isinstance(model,torch.nn.Module): raise ValueError('No detector in checkpoint')
    if not all(torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError('Checkpoint contains non-finite tensors')
    names=model.names
    labels=names.values() if isinstance(names,dict) else names
    if not any(str(label).lower() in ('ball','sports ball') for label in labels):
        raise ValueError('Checkpoint does not contain a ball class')
    return model


def inspect_checkpoint(path):
    """Validate with the restricted Torch loader, allowing installed NN classes only."""
    checkpoint=_load_checked_checkpoint(path)
    model=_checked_model(checkpoint)
    info={'names':model.names,'parameters':sum(p.numel() for p in model.parameters()),
          'epoch':checkpoint.get('epoch'),'restricted_load':True}
    del checkpoint,model
    return info


def export_inference_checkpoint(source, destination):
    """Copy validated EMA weights from a training checkpoint, excluding optimizer state."""
    destination=Path(destination)
    if destination.exists(): raise FileExistsError('Existing checkpoints are preserved')
    checkpoint=_load_checked_checkpoint(source,allow_training_namespace=True)
    model=_checked_model(checkpoint)
    source_epoch=checkpoint.get('epoch')
    args=getattr(model,'args',{})
    model.args=dict(args) if not isinstance(args,dict) else args
    train_args=checkpoint.get('train_args') or model.args
    train_args=dict(train_args) if not isinstance(train_args,dict) else train_args
    destination.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'model':model.cpu().half().eval(),'ema':None,'epoch':-1,
                'train_args':train_args,'version':checkpoint.get('version')},destination)
    return {**inspect_checkpoint(destination),'source_epoch_zero_based':source_epoch,
            'source_weights':'ema' if checkpoint.get('ema') is not None else 'model'}


def ious(boxes,target):
    if target is None or not len(boxes): return np.zeros(len(boxes))
    boxes=np.asarray(boxes,dtype=float);target=np.asarray(target,dtype=float)
    area=np.maximum(0,boxes[:,2:]-boxes[:,:2]).prod(axis=1)
    intersection=np.maximum(0,np.minimum(boxes[:,2:],target[2:])-np.maximum(boxes[:,:2],target[:2])).prod(axis=1)
    return intersection/np.maximum(1e-9,area+np.maximum(0,target[2:]-target[:2]).prod()-intersection)


def operating_point(rows,confidence,appearance=False):
    true_positive=false_positive=negatives_with_predictions=positive_frames=covered=negative_frames=0
    for row in rows:
        items=[d for d in row['detections'] if d['confidence']>=confidence and (not appearance or d['appearance_rejection'] is None)]
        overlap=ious([d['box'] for d in items],row['target'])
        matched=int(bool(len(overlap) and overlap.max()>=.5))
        true_positive+=matched;false_positive+=len(items)-matched
        if row['target'] is not None:
            positive_frames+=1
            a,b,c,d=row['target']
            covered+=any(a-4<=(p['box'][0]+p['box'][2])/2<=c+4 and
                         b-4<=(p['box'][1]+p['box'][3])/2<=d+4 for p in items)
        else:
            negative_frames+=1;negatives_with_predictions+=bool(items)
    precision=true_positive/max(1,true_positive+false_positive)
    recall=true_positive/max(1,positive_frames)
    return {'confidence':confidence,'tp_iou50':true_positive,'fp_iou50':false_positive,
            'positive_frames':positive_frames,'negative_frames':negative_frames,
            'precision_iou50':round(precision,4),'recall_iou50':round(recall,4),
            'f1_iou50':round(2*precision*recall/max(1e-9,precision+recall),4),
            'center_coverage_frames':covered,'negative_frames_with_detections':negatives_with_predictions}


def scores(rows):
    correct=[];confidence=[];targets=[]
    thresholds=np.linspace(.5,.95,10)
    for row in rows:
        items=row['detections'];overlap=ious([d['box'] for d in items],row['target'])
        matched=np.zeros((len(items),10),dtype=bool)
        if row['target'] is not None:
            targets.append(0)
            if len(items):
                index=int(np.argmax(overlap));matched[index]=overlap[index]>=thresholds
        correct.extend(matched);confidence.extend(d['confidence'] for d in items)
    if not confidence or not targets: return {'map50':0.,'map50_95':0.}
    results=ap_per_class(np.asarray(correct),np.asarray(confidence),np.zeros(len(confidence)),np.asarray(targets),plot=False)
    ap=results[5]
    return {'map50':round(float(ap[:,0].mean()),4),'map50_95':round(float(ap.mean()),4)}


def evaluate(model_path,records,snapshot,output,name,device='cpu',image_size=960,color_mode='lime'):
    info=inspect_checkpoint(model_path)
    model=YOLO(str(model_path))  # File validated by the restricted loader above.
    names=model.names
    classes=[int(key) for key,value in names.items() if str(value).lower() in ('ball','sports ball')]
    inputs=[str(snapshot/row['image']) for row in records]
    started=time.perf_counter();rows=[]
    with (output/(name+'.predictions.jsonl')).open('w',encoding='utf-8') as stream:
        # Ultralytics treats a list of images as one batch, irrespective of
        # batch=. Bound the list itself to keep CPU memory use predictable.
        for start in range(0,len(records),2):
            predictions=model.predict(source=inputs[start:start+2],imgsz=image_size,conf=.001,iou=.7,classes=classes,
                                      device=device,batch=2,stream=False,verbose=False,save=False)
            for number,(record,prediction) in enumerate(zip(records[start:start+2],predictions),start+1):
                image=prediction.orig_img
                items=[]
                for box in prediction.boxes:
                    coordinates=box.xyxy[0].cpu().tolist();value=float(box.conf[0])
                    reason=rejection_reason(image,Detection(*coordinates,value),color_mode)
                    items.append({'box':coordinates,'confidence':value,'appearance_rejection':reason})
                row={'id':record['id'],'frame':record['frame'],'source_key':record['source_key'],
                     'target':record['box_px'],'detections':items}
                rows.append(row);stream.write(json.dumps(row)+'\n');stream.flush()
                if number%20==0: print(f'{name}: {number}/{len(records)} frames',flush=True)
    report={**info,**scores(rows),'frames':len(rows),'seconds':round(time.perf_counter()-started,2),
            'image_size':image_size,'appearance_mode':color_mode,
            'operating_points':[operating_point(rows,c) for c in (.06,.10,.15,.25,.50)],
            'appearance_at_010':operating_point(rows,.10,appearance=True)}
    del model;gc.collect()
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot',type=Path,required=True)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--base',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists(): raise FileExistsError('Choose a new evaluation output folder')
    torch.set_num_threads(min(4,torch.get_num_threads()))
    records=[json.loads(line) for line in (args.snapshot/'annotations.jsonl').read_text().splitlines()]
    validation=[r for r in records if r['split']=='val']
    training_keys={r['source_key'] for r in records if r['split']=='train'}
    validation_keys={r['source_key'] for r in validation}
    if not validation or training_keys&validation_keys: raise ValueError('Validation must use separate source recordings')
    for path in (args.candidate,args.baseline):
        lineage=json.loads(path.with_suffix('.training.json').read_text())
        if set(lineage['training_source_keys'])&validation_keys:
            raise ValueError('Checkpoint was trained on the proposed validation recording')
    args.output.mkdir(parents=True)
    report={'snapshot':str(args.snapshot),'validation_source_keys':sorted(validation_keys),
            'image_size':960,'device':'cpu','threads':torch.get_num_threads(),
            'primary_operating_confidence':.10,'note':'One short validation flight; no production/generalization claim. Appearance check excludes temporal rescue; full tracking is evaluated separately.',
            'models':{}}
    models=[('friend',args.baseline),('kaggle',args.candidate)]
    if args.base: models.append(('coco',args.base))
    for name,path in models:
        report['models'][name]=evaluate(path,validation,args.snapshot,args.output,name)
        (args.output/'comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(name,json.dumps({k:v for k,v in report['models'][name].items() if k!='operating_points'}),flush=True)


if __name__=='__main__': main()
