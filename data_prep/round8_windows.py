"""Windows entry point. build_round8_windows.py inserts the shared Round 8 recipe."""
from pathlib import Path
import argparse
import gc
import getpass
import hashlib
import json
import os
import random
import shutil
import sys
import time
import zipfile
from collections import Counter
from threading import Event
from uuid import uuid4

WORK = Path(__file__).resolve().parent
RUN = WORK/'training'
TURF = WORK/'input/ball_dataset'
KIT = WORK/'input/round8'
LOCAL = RUN/'local'
PUB = RUN/'public_clean'
READY = RUN/'prepared.json'
TURF_SHA = '65f72b7b001a754149a910a44a1f182af1b58d728b79107445dc8447ae37b83c'


def check_gpu():
    if not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable. Check nvidia-smi, update the NVIDIA driver and install the cu128 wheels.')
    import torchvision
    x=torch.ones((32,32), device='cuda:0')
    assert (x@x)[0,0].item()==32
    torchvision.ops.nms(torch.tensor([[0.,0.,3.,3.]],device='cuda:0'),x[0,:1],.5)
    torch.cuda.synchronize()
    print('GPU OK', torch.cuda.get_device_name(0), 'CUDA', torch.version.cuda,
          'VRAM GiB', round(torch.cuda.get_device_properties(0).total_memory/2**30,1))


def download_public(target):
    import requests
    if not sys.stdin.isatty():
        raise SystemExit('Open an interactive PowerShell window to enter the key.')
    key = getpass.getpass('Private Roboflow key (hidden, Enter to cancel): ').strip()
    if not key:
        raise SystemExit('Cancelled.')
    api='https://api.roboflow.com/cricket-ball-tracking-dataset/new-ball-tracking/1/yolov8'
    error = 'Export took too long.'
    part = target.with_suffix('.part')
    try:
        for _ in range(45):
            response=requests.get(api,headers={'Authorization':'Bearer '+key},timeout=60,allow_redirects=False)
            if response.status_code==202:
                print('Waiting for Roboflow to prepare the export...')
                time.sleep(8)
                continue
            if response.status_code!=200:
                error=f'Roboflow HTTP {response.status_code}. Check the private key and export access.'
                break
            link=response.json()['export']['link']
            if not link.startswith('https://'):
                raise ValueError()
            with requests.get(link,stream=True,timeout=120) as data:
                data.raise_for_status()
                with part.open('wb') as out:
                    for chunk in data.iter_content(1024**2):
                        out.write(chunk)
                        if out.tell()>8*1024**3:
                            raise ValueError()
                        if out.tell()%(100*1024**2)==0:
                            print('Downloaded',out.tell()//1024**2,'MiB')
            if not zipfile.is_zipfile(part):
                raise ValueError()
            part.replace(target)
            return
    except (requests.RequestException,ValueError,KeyError,TypeError,AttributeError):
        error='Download failed. Check Internet and Roboflow access.'
    raise SystemExit(error+' Retry or save the v1 YOLOv8 ZIP beside this script as public.zip.')


def extract_once(archive, folder):
    # Scanners on Windows can lock freshly expanded folders against renaming.
    complete=WORK/(folder.name+'.extracted')
    if folder.is_dir() and complete.is_file():
        return
    print('Extracting',archive.name)
    unpack(archive,folder)
    complete.write_text('ok')


def stage(name,seed,training,epochs,lr):
    check_gpu()
    out=RUN/name
    best=out/'weights/best.pt'
    done=out/'complete.json'
    last=out/'weights/last.pt'
    if done.is_file():
        record=json.loads(done.read_text())
        if record['seed_sha256']!=sha(seed) or record['best_sha256']!=sha(best):
            raise SystemExit('Checkpoint changed. Stopping.')
        print('Already completed',name)
        return best
    if out.exists() and not last.is_file():
        backup=out.with_name(name+'_partial_'+uuid4().hex[:8])
        out.rename(backup)
        print('No saved epoch. Preserved partial files at',backup)
    cfg=RUN/(name+'.yaml')
    cfg.write_text(yaml.safe_dump(dict(path=str(LOCAL), train=str(training.resolve()),
                                       val='images/val', names={0:'sports ball'})))
    if last.is_file():
        model=YOLO(str(last))
        if model.ckpt.get('epoch',-1)<0 or model.ckpt.get('optimizer') is None:
            raise SystemExit(f'{last} cannot resume. Preserve this folder and check the results before restarting.')
        print('Resuming',name,'after epoch',model.ckpt['epoch']+1)
        model.train(resume=True,data=str(cfg),batch=args.batch,device=0,workers=0,save_dir=str(out))
    else:
        model=YOLO(str(seed))
        assert 'sports ball' in model.names.values()
        # INSERT train_call
    assert best.is_file()
    write_json(done,dict(seed_sha256=sha(seed),best_sha256=sha(best)))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return best


def prepare():
    global counts,manifest
    archive=WORK/'public.zip'
    if not archive.exists():
        download_public(archive)
    src=WORK/'public_data'
    extract_once(archive,src)
    exports=[p.parent for p in src.rglob('data.yaml') if (p.parent/'train/images').is_dir()]
    if len(exports)!=1:
        raise SystemExit('Use the v1 YOLOv8 object detection export.')
    PUBLIC=exports[0]
    if RUN.exists():
        if any((RUN/n).exists() for n in ['public','turf']):
            raise SystemExit('Training folders exist. Check the saved run first.')
        RUN.rename(WORK/('unfinished_prep_'+uuid4().hex[:8]))
    RUN.mkdir()
    print('Auditing public labels and screening for duplicates...')
    # INSERT public
    # INSERT turf
    write_json(READY,dict(manifest=str(manifest.relative_to(RUN)),counts=counts,
                          manifest_sha=sha(manifest),root=str(WORK)))


def run_training():
    global candidate,stage1,base,counts,manifest
    state=json.loads(READY.read_text())
    manifest=RUN/state['manifest']
    counts=state['counts']
    if state['root']!=str(WORK) or state['manifest_sha']!=sha(manifest):
        raise SystemExit('The prepared folder moved or the training list changed. Use the original folder.')
    base=TURF/'base_yolo26s.pt'
    stage1=stage('public',base,PUB/'images/train',5,.00035)
    candidate=stage('turf',stage1,manifest,25,.00015)
    # INSERT lineage
    if not (RUN/'comparison.json').is_file():
        pack()
    print('Checking tracking and bounce cases. A weights ZIP is already available.')
    # INSERT comparison


if __name__=='__main__':
    if 'EXPECTED' not in globals():
        raise SystemExit('Use train.py in the generated Windows ZIP.')
    if not __debug__:
        raise SystemExit('Run without -O so validation checks stay enabled.')
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['check','prepare','train'])
    parser.add_argument('--batch',type=int,choices=[1,2,4],default=2)
    args=parser.parse_args()
    os.chdir(WORK)
    import cv2, numpy as np, torch, yaml
    from ultralytics import YOLO
    if args.action!='prepare':
        check_gpu()
    if args.action=='check':
        sys.exit(0)
    if not KIT.exists() or not (WORK/'input.extracted').is_file():
        archive=WORK/'round8_turf.zip'
        print('Verifying turf ZIP...')
        if sha(archive)!=TURF_SHA:
            raise SystemExit('Turf ZIP does not match. Copy the original again.')
        extract_once(archive,WORK/'input')
    kits=[KIT/'round8_manifest.json']
    if sha(kits[0])!=EXPECTED:
        raise SystemExit('Wrong input manifest.')
    # INSERT verify
    if not READY.exists():
        if args.action!='prepare':
            raise SystemExit('Run prepare first.')
        prepare()
    if args.action=='prepare':
        print('PREPARED. Open training/preview.jpg before starting training.')
    else:
        run_training()
