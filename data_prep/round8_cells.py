# %% setup
from pathlib import Path
from collections import Counter
import hashlib, json, random, shutil, zipfile, sys
from uuid import uuid4

INPUT = Path('/kaggle/input')
WORK = Path('/kaggle/working')
RUN = WORK / ('r8_' + uuid4().hex[:8])
RUN.mkdir()
EXPECTED = 'ebb14962d6781aaa88f1fea3a95e21da11c3711fa1f39eac59ccb28c023fda4a'
PUBLIC_URL = 'https://universe.roboflow.com/cricket-ball-tracking-dataset/new-ball-tracking/dataset/1'
# Leave off when uploading the Roboflow ZIP directly.
USE_ROBOFLOW_SECRET = False

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')

def unpack(archive, dest):
    with zipfile.ZipFile(archive) as z:
        if sum(m.file_size for m in z.infolist()) > 8 * 1024**3:
            raise ValueError('Unexpectedly large input ZIP')
        for m in z.infolist():
            if not (dest/m.filename).resolve().is_relative_to(dest.resolve()):
                raise ValueError('Invalid ZIP path')
        z.extractall(dest)

def discover():
    kits = list(INPUT.rglob('round8_manifest.json'))
    publics = [p.parent for p in INPUT.rglob('data.yaml')
               if (p.parent/'train/images').is_dir() and (p.parent/'train/labels').is_dir()]
    for archive in INPUT.rglob('*.zip'):
        if not zipfile.is_zipfile(archive):
            continue
        with zipfile.ZipFile(archive) as z:
            names = z.namelist()
        if any(n.endswith('round8_manifest.json') for n in names):
            out = RUN/('kit_'+uuid4().hex[:6])
            unpack(archive, out)
            kits.extend(out.rglob('round8_manifest.json'))
        elif any(n.endswith('data.yaml') for n in names) and any('train/images/' in n for n in names):
            out = RUN/('public_'+uuid4().hex[:6])
            unpack(archive, out)
            publics.extend(p.parent for p in out.rglob('data.yaml') if (p.parent/'train/images').is_dir())
    return kits, publics

def public_download():
    import requests, time
    from kaggle_secrets import UserSecretsClient
    key = UserSecretsClient().get_secret('ROBOFLOW_API_KEY')
    api = 'https://api.roboflow.com/cricket-ball-tracking-dataset/new-ball-tracking/1/yolov8'
    for _ in range(30):
        try:
            r = requests.get(api, params={'api_key':key}, timeout=45)
            if r.status_code == 202:
                time.sleep(6)
                continue
            if r.status_code != 200:
                break
            link = r.json()['export']['link']
            if not link.startswith('https://'):
                break
            with requests.get(link, stream=True, timeout=120) as data:
                data.raise_for_status()
                with (RUN/'public.zip').open('wb') as file:
                    for chunk in data.iter_content(1<<20):
                        file.write(chunk)
        except Exception:
            break  # Never print a signed URL or key.
        unpack(RUN/'public.zip', RUN/'public_export')
        return [p.parent for p in (RUN/'public_export').rglob('data.yaml')]
    raise RuntimeError('Roboflow export unavailable. Attach the v1 YOLOv8 ZIP directly and switch off USE_ROBOFLOW_SECRET.')

kits, publics = discover()
if len(kits) != 1 or sha(kits[0]) != EXPECTED:
    raise ValueError('Attach the matching round8_turf.zip once as a private dataset.')
if not publics and USE_ROBOFLOW_SECRET:
    publics = public_download()
if len(publics) != 1:
    raise ValueError('Attach NEW BALL TRACKING v1 in YOLOv8 format once. Remove other public exports.')
PUBLIC = publics[0]
KIT = kits[0].parent
TURF = KIT.parent/'ball_dataset'
files = json.loads(kits[0].read_text())
for name, checksum in files.items():
    path = KIT.parent/name
    if not path.exists() and checksum==hashlib.sha256(b'').hexdigest():
        continue  # Kaggle may omit zero-byte labels and the empty __init__.py.
    if not path.is_file() or sha(path) != checksum:
        raise ValueError('Input missing or changed: '+name)
rows = list(map(json.loads,(TURF/'annotations.jsonl').read_text().splitlines()))
train = [r for r in rows if r['split']=='train']
val = [r for r in rows if r['split']=='val']
groups = lambda rr: sorted({r['group'] for r in rr})
sources = lambda rr: sorted({r['source_key'] for r in rr})
assert len(train)==2212 and len(val)==96 and sum(r['kind']=='ball' for r in train)==715
assert not set(groups(train)) & set(groups(val)) and not set(sources(train)) & set(sources(val))
assert not {files['ball_dataset/'+r['image']] for r in train} & {files['ball_dataset/'+r['image']] for r in val}
print('TURF VERIFIED', len(train), 'train', len(val), 'validation', groups(val), 'Public:', PUBLIC)
# %% dependencies
import subprocess
subprocess.run([sys.executable,'-m','pip','install','-q','ultralytics==8.4.227','pyyaml'], check=True)
import cv2, numpy as np, torch, yaml
from ultralytics import YOLO
from PIL import Image
from IPython.display import display
print('Accelerator:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU • preparation only')
# %% public
def audit_public(source, output):
    cfg = yaml.safe_load((source/'data.yaml').read_text(encoding='utf-8-sig'))
    info = cfg.get('roboflow') or {}
    if (info.get('project', 'new-ball-tracking') != 'new-ball-tracking'
            or info.get('workspace','cricket-ball-tracking-dataset') != 'cricket-ball-tracking-dataset'
            or str(info.get('version',1)) != '1'):
        raise ValueError('Wrong Roboflow project or version')
    names = cfg['names']
    mapping = dict(enumerate(names)) if isinstance(names,list) else {int(k):v for k,v in names.items()}
    ids = {k for k,v in mapping.items() if str(v).lower().strip().replace('_',' ') in
           {'ball','sports ball','cricket ball','cricketball','leather ball'}}
    print('Public classes', mapping, '→ keep', ids)
    if not ids:
        raise ValueError('No recognized ball class. Inspect data.yaml before training.')
    counts, seen, records = Counter(), set(files.values()), []
    def visual_hash(im):
        gray = cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(32,32),interpolation=cv2.INTER_AREA)
        d = cv2.dct(gray.astype(np.float32))[:8,:8].ravel()[1:]
        return int.from_bytes(np.packbits(d > np.median(d)).tobytes(),'big')
    holdout = [visual_hash(cv2.imread(str(TURF/r['image']))) for r in val]
    for part in ('images','labels'):
        (output/part/'train').mkdir(parents=True)
    for p in sorted((source/'train/images').rglob('*')):
        if p.suffix.lower() not in {'.jpg','.jpeg','.png','.webp'}:
            continue
        counts['scanned'] += 1
        label = source/'train/labels'/p.relative_to(source/'train/images').with_suffix('.txt')
        try:
            boxes = []
            for line in label.read_text(encoding='utf-8-sig').splitlines():
                if not line.strip():
                    continue
                cls,*values = line.split()
                if int(cls) not in mapping:
                    raise ValueError
                if int(cls) not in ids:
                    continue
                x,y,w,h = map(float,values)
                if not (w>0 and h>0 and w*h<=.03 and 0<=x-w/2<x+w/2<=1 and 0<=y-h/2<y+h/2<=1):
                    raise ValueError
                boxes.append((x,y,w,h))
            if not boxes:
                counts['no_ball_label_skipped'] += 1
                continue
            im = cv2.imread(str(p))
            if im is None:
                raise ValueError
            height,width = im.shape[:2]
            for x,y,w,h in boxes:
                if min(w*width,h*height)<2 or not 1/8 <= w*width/(h*height) <= 8:
                    raise ValueError
        except (OSError,ValueError,cv2.error):
            counts['bad_image_or_label'] += 1
            continue
        digest = sha(p)
        if digest in seen:
            counts['duplicate'] += 1
            continue
        key = visual_hash(im)
        if any((key ^ other).bit_count() <= 5 for other in holdout):
            counts['similar_to_validation'] += 1
            continue
        seen.add(digest)
        name = digest[:24]
        shutil.copyfile(p,output/'images/train'/(name+p.suffix.lower()))
        txt = ''.join('0 '+' '.join(map(str,box))+'\n' for box in sorted(set(boxes)))
        (output/'labels/train'/(name+'.txt')).write_text(txt)
        records.append([p.name,digest,hashlib.sha256(txt.encode()).hexdigest()])
        counts['accepted'] += 1
        counts['elongated_boxes'] += sum(max(w*width,h*height)>1.6*min(w*width,h*height) for x,y,w,h in boxes)
    return dict(source=PUBLIC_URL, author='Cricket Ball Tracking DATASET', license='CC BY 4.0',
                changes='Train only, ball boxes remapped to 0, deduplicated and filtered',
                classes=mapping, counts=dict(counts), images=records)

PUB = RUN/'public_clean'
audit = audit_public(PUBLIC,PUB)
print('PUBLIC AUDIT',audit['counts'])
assert audit['counts'].get('accepted',0)>=500, 'Too few valid public images. Check the export before spending GPU time.'
write_json(RUN/'public_audit.json',audit)
# %% turf
# Only the hash-checked bundled helper is loaded, never code from the public export.
import importlib.util
spec = importlib.util.spec_from_file_location('views', TURF/'train_ball_yolo26.py')
views = importlib.util.module_from_spec(spec)
spec.loader.exec_module(views)
# Use the manifest as the allowlist. Avoid missing zero-byte labels and read-only Kaggle caches.
LOCAL = RUN/'local'
for split in ('train','val'):
    for part in ('images','labels'):
        (LOCAL/part/split).mkdir(parents=True)
for r in rows:
    for field in ('image','label'):
        src = TURF/r[field]
        dst = LOCAL/r[field]
        if field=='label' and r['kind']=='no_ball':
            dst.touch()
        else:
            shutil.copyfile(src,dst)
manifest, counts = views.training_views(LOCAL,RUN/'views')
rng = np.random.default_rng(806)
palette = {'red':(0,206,.76), 'pink':(165,160,1.02), 'white':(0,8,1.08), 'orange':(13,222,1.0)}
def variant(image, box, colour, dx, dy):
    # Feather the edit at the edges of the labelled ball. Preserve texture and vary exposure.
    h,w = image.shape[:2]
    x1,y1,x2,y2 = box
    left,top = max(0,int(x1)-2),max(0,int(y1)-2)
    right,bottom = min(w,int(x2)+3),min(h,int(y2)+3)
    patch = image[top:bottom,left:right]
    yy,xx = np.mgrid[top:bottom,left:right]
    dist2 = ((xx+.5-(x1+x2)/2)/((x2-x1)/2))**2 + ((yy+.5-(y1+y2)/2)/((y2-y1)/2))**2
    alpha = np.clip((1-dist2)*2.4,0,1)[...,None] * .92
    hsv = cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
    hue,sat,gain = palette[colour]
    hsv[...,0] = hue
    hsv[...,1] = sat
    hsv[...,2] = np.clip(hsv[...,2]*gain,0,255)
    patch[:] = np.rint(patch*(1-alpha) + cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)*alpha)
    k = max(abs(dx),abs(dy))
    if k:
        kernel = np.zeros((2*k+1,2*k+1),np.float32)
        cv2.line(kernel,(k-dx,k-dy),(k+dx,k+dy),1)
        image = cv2.filter2D(image,-1,kernel/kernel.sum())
    return image, [(x1+x2)/2/w,(y1+y2)/2/h,(x2-x1+2*abs(dx))/w,(y2-y1+2*abs(dy))/h]

def add_colour_views():
    # Wider, randomly placed context than the original tight crops.
    folder = RUN/'colours'
    for part in ('images','labels'):
        (folder/part/'train').mkdir(parents=True)
    added, stats = [],Counter()
    examples = []
    for i,r in enumerate(rng.permutation([r for r in train if r['kind']=='ball'])):
        im = cv2.imread(str(LOCAL/r['image']))
        h,w = im.shape[:2]
        x1,y1,x2,y2 = r['box_px']
        size = min(w,h,960)
        x = int(np.clip((x1+x2)/2-rng.uniform(.20,.80)*size,0,w-size))
        y = int(np.clip((y1+y2)/2-rng.uniform(.20,.80)*size,0,h-size))
        box = [x1-x,y1-y,x2-x,y2-y]
        if min(*box[:2],size-box[2],size-box[3]) < 8:
            continue
        colour = ('red','pink','white','orange','red','pink')[i%6]
        angle = rng.uniform(0,np.pi)
        length = rng.uniform(.12,.45)*min(14,x2-x1,y2-y1) if rng.random()<.65 else 0
        dx,dy = round(length*np.cos(angle)),round(length*np.sin(angle))
        result, coords = variant(im[y:y+size,x:x+size].copy(),box,colour,dx,dy)
        path = folder/'images/train'/(r['id']+'.jpg')
        if not cv2.imwrite(str(path),result,[cv2.IMWRITE_JPEG_QUALITY,96]):
            raise IOError(path)
        (folder/'labels/train'/(r['id']+'.txt')).write_text('0 '+' '.join(map(str,coords))+'\n')
        added.append(str(path))
        stats[colour]+=1
        stats['motion_blur']+=int(bool(dx or dy))
        if len(examples)<12:
            examples.append((path,coords))
    with manifest.open('a') as f:
        f.writelines(p+'\n' for p in added)
    return dict(stats),examples

def preview(samples):
    tiles=[]
    for path,(x,y,w,h) in samples:
        im=cv2.imread(str(path))
        H,W=im.shape[:2]
        s=min(W,H,max(76,round(3*max(w*W,h*H))))
        a=int(np.clip(x*W-s/2,0,W-s))
        b=int(np.clip(y*H-s/2,0,H-s))
        tile=cv2.resize(im[b:b+s,a:a+s],(148,148))
        xy=lambda u,v: (round((u*W-a)*148/s),round((v*H-b)*148/s))
        cv2.rectangle(tile,xy(x-w/2,y-h/2),xy(x+w/2,y+h/2),(255,255,0),1)
        tiles.append(tile)
    return np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,12,4)])

def turn_views():
    # A vertical turn may be a bounce, bat strike or noise. Only the human ball
    # boxes supervise training. One extra view per nearby positive at most.
    boxes={(r['source_key'],r['frame']):r for r in train if r['kind']=='ball'}
    nearby=set()
    for (source,f),r in boxes.items():
        if (source,f-1) not in boxes or (source,f+1) not in boxes:
            continue
        if r['box_px'][3]>max(boxes[source,t]['box_px'][3] for t in (f-1,f+1))+2:
            nearby.update((source,t) for t in range(f-2,f+3) if (source,t) in boxes)
    folder=RUN/'turns'
    for part in ('images','labels'):
        (folder/part/'train').mkdir(parents=True)
    with manifest.open('a') as records:
        for key in sorted(nearby):
            r=boxes[key]
            gray=cv2.imread(str(LOCAL/r['image']),cv2.IMREAD_GRAYSCALE)
            # Remove hue as a shortcut while keeping the original motion streak.
            gray=cv2.convertScaleAbs(gray,alpha=float(rng.uniform(.8,1.12)))
            dest=folder/r['image']
            if not cv2.imwrite(str(dest),gray,[cv2.IMWRITE_JPEG_QUALITY,92]):
                raise IOError(dest)
            shutil.copyfile(LOCAL/r['label'],folder/r['label'])
            records.write(str(dest)+'\n')
    return len(nearby)

counts['synthetic'],examples = add_colour_views()
counts['near_turn_grayscale']=turn_views()
public_preview = []
for name,digest,_ in random.Random(42).sample(audit['images'],12):
    p=PUB/'images/train'/(digest[:24]+Path(name).suffix.lower())
    box=(PUB/'labels/train'/(p.stem+'.txt')).read_text().splitlines()[0]
    public_preview.append((p,list(map(float,box.split()[1:]))))
grid = np.vstack([preview(public_preview),preview(examples)])
cv2.imwrite(str(RUN/'preview.jpg'),grid)
display(Image.fromarray(grid[:,:,::-1]))
print('Top three rows: public boxes. Bottom three: synthetic training views.',counts)
print('Check that boxes follow balls and streaks. Stop here if many boxes cover other objects.')
print('Training views:',len(manifest.read_text().splitlines()),'Original validation:',len(val))
# %% train_config
from threading import Event
import gc
def require_gpu():
    if not Path('/kaggle/input').is_dir() or not torch.cuda.is_available():
        raise RuntimeError('Training requires a Kaggle GPU. Select a GPU and run from the top if the session restarted.')
require_gpu()
print('GPU check passed:', torch.cuda.get_device_name(0), '— run section 6 to start training.')

def train_stage(name, seed, training, epochs, lr):
    require_gpu()
    out = RUN/name
    best = out/'weights/best.pt'
    if best.is_file() and (out/'complete.json').exists():
        print('Already complete',name)
        return best
    if out.exists():
        last = out/'weights/last.pt'
        if not last.is_file():
            raise RuntimeError('Partial run has no last.pt. Inspect the original training error before retrying.')
        if not (RUN/(name+'.yaml')).is_file():
            raise RuntimeError('Missing training configuration for saved checkpoint. Inspect this run before retrying.')
        model = YOLO(str(last))
        if model.ckpt.get('optimizer') is None:
            if not best.is_file() or not (out/'results.csv').is_file():
                raise RuntimeError('Finalized checkpoint is missing its best weights or metrics. Inspect this run.')
            print('Training finished before the completion marker was written:', name)
        else:
            print('Resuming', name, 'after epoch', model.ckpt.get('epoch', -1)+1)
            model.train(resume=True, data=str(RUN/(name+'.yaml')), device=0, batch=2)
            if not best.is_file():
                raise RuntimeError('Resume ended without best.pt. Inspect the training output.')
        write_json(out/'complete.json',dict(seed_sha256=sha(seed),best_sha256=sha(best)))
        del model
        gc.collect()
        torch.cuda.empty_cache()
        return best
    cfg = RUN/(name+'.yaml')
    cfg.write_text(yaml.safe_dump(dict(path=str(LOCAL),train=str(training.resolve()),
                                       val='images/val',names={0:'sports ball'})))
    model=YOLO(str(seed))
    assert 'sports ball' in model.names.values()
    model.train(data=str(cfg), epochs=epochs, imgsz=960, batch=4, device=0, workers=2,
                project=str(RUN), name=name, exist_ok=False, cache=False, seed=42,
                optimizer='AdamW',lr0=lr, lrf=.08, warmup_bias_lr=0.,warmup_epochs=1.,
                cos_lr=True, weight_decay=.0005, patience=6, save_period=5, plots=True,
                hsv_h=.015,hsv_s=.30,hsv_v=.32,scale=.18,translate=.07,fliplr=.5,
                flipud=0.,mosaic=.12 if name=='turf' else 0.,close_mosaic=4 if name=='turf' else 0.,
                mixup=0., degrees=2.)
    assert best.is_file()
    write_json(out/'complete.json',dict(seed_sha256=sha(seed),best_sha256=sha(best)))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return best

# %% stage1
base = TURF/'base_yolo26s.pt'
stage1 = train_stage('public',base,PUB/'images/train',5,.00035)
print('Public stage finished',stage1)
# %% stage2
candidate = train_stage('turf',stage1,manifest,25,.00015)
lineage = dict(stage='round8_turf', training_groups=groups(train),training_source_keys=sources(train),
               class_name='sports ball', checkpoint_sha256=sha(candidate), starting_checkpoint_sha256=sha(stage1),
               original_seed_sha256=sha(base), input_manifest=EXPECTED, training_views=counts,
               public_audit_sha256=sha(RUN/'public_audit.json'), public_source=PUBLIC_URL,
               validation_groups=groups(val), promotion_allowed=False)
write_json(candidate.with_suffix('.training.json'),lineage)

def pack():
    target = WORK/('ball_training_results_round8_'+RUN.name[3:]+'.zip')
    with zipfile.ZipFile(target.with_suffix('.partial'),'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for p in (candidate, candidate.with_suffix('.training.json'), RUN/'turf/weights/last.pt',
                  RUN/'public_audit.json',RUN/'preview.jpg', KIT/'cases.json',TURF/'training_package.json'):
            z.write(p,'round7_input.json' if p.name=='training_package.json' else
                    'weights/'+p.name if p.parent.name=='weights' else p.name)
        for name in ('public','turf'):
            for item in ('args.yaml','results.csv','results.png','complete.json'):
                p = RUN/name/item
                if p.exists():
                    z.write(p,name+'/'+item)
        if (RUN/'comparison.json').exists():
            z.write(RUN/'comparison.json','comparison.json')
    target.with_suffix('.partial').replace(target)
    print('DOWNLOAD',target,'size MB',round(target.stat().st_size/1e6))
    return target

result = pack()
print('Weights are safe to download now. Run the comparison next for the final ZIP.')
# %% comparison
# Use the frozen Studio tracker and original, unaugmented review clips.
require_gpu()
sys.path.insert(0,str(KIT))
from umpire.ball_tracking import track_clip
from umpire.tracklet_linking import path_id, primary_path
assert Path(sys.modules['umpire.ball_tracking'].__file__).resolve().is_relative_to(KIT.resolve())
cases = json.loads((KIT/'cases.json').read_text())
ordered = sorted(val,key=lambda r:r['frame'])
assert [r['frame'] for r in ordered]==list(range(1944,2040))
phoenix = RUN/'phoenix.avi'
writer = cv2.VideoWriter(str(phoenix),cv2.VideoWriter_fourcc(*'FFV1'),ordered[0]['fps'],
                         (ordered[0]['width'],ordered[0]['height']))
if not writer.isOpened():
    raise RuntimeError('FFV1 export failed. Download the weights ZIP from the previous cell.')
try:
    for r in ordered:
        writer.write(cv2.imread(str(LOCAL/r['image'])))
finally:
    writer.release()

def score_phoenix(output):
    trace = list(map(json.loads,output.with_suffix('.tracks.jsonl').read_text().splitlines()))
    smooth = {(v['frame'],v['id']):v['kind'] for v in
              map(json.loads,output.with_suffix('.trajectory.jsonl').read_text().splitlines())}
    assert len(trace)==len(ordered)
    correct=wrong=absent_fp=0
    for row,label in zip(trace,ordered):
        identity=primary_path(row)
        obs = [o for o in row['observations'] if path_id(o)==identity and
               smooth.get((row['frame'],identity))=='smoothed_measurement']
        if not obs:
            continue
        target = label['box_px']
        hit = False
        if target is not None:
            a,b,c,d = target
            hit = any(a-4<=(o['box'][0]+o['box'][2])/2<=c+4 and
                      b-4<=(o['box'][1]+o['box'][3])/2<=d+4 for o in obs)
        correct+=int(hit)
        wrong+=int(not hit)
        absent_fp+=int(target is None)
    return dict(correct_of_79=correct,missed=79-correct,wrong_observed_frames=wrong,
                false_tracks_on_17_absent=absent_fp)

def contact_check(case,events):
    near = [e for e in events if abs(e['frame']-case['target'])<=2]
    report = dict(source=case['source'],frame=case['source_frame'],kind=case['kind'],
                  all_candidates=[dict(offset=e['frame']-case['target'],point=e['point'],method=e['method']) for e in events])
    if case['point'] is None:
        return dict(report, false_turn_within_2_frames=bool(near))
    # Closest in time first. Report even a bad spatial miss. Never match from a different delivery.
    if not near:
        return dict(report, found_in_time=False, within_20px=False)
    e=min(near,key=lambda e:abs(e['frame']-case['target']))
    err=float(np.linalg.norm(np.subtract(e['point'],case['point'])))
    return dict(report,found_in_time=True,frame_error=e['frame']-case['target'],
                pixel_error=round(err,2),within_20px=err<=20)

def contact_evidence(case,output):
    # Measure available tracking evidence on either side of contact, even on a miss.
    # A primary observation can still be the wrong object, so retain the box for review.
    points=[]
    for row in map(json.loads,output.with_suffix('.tracks.jsonl').read_text().splitlines()):
        delta=row['frame']-case['target']
        if abs(delta)>6:
            continue
        for obj in row['observations']:
            if path_id(obj)==primary_path(row):
                points.append(dict(offset=delta,path=path_id(obj),box=obj['box'],confidence=obj['confidence']))
    return dict(before=sum(p['offset']<0 for p in points),after=sum(p['offset']>0 for p in points),
                near_contact_observations=points)

def compare(weights,name):
    def run(source,count,fps,release=None):
        output=RUN/'checks'/name/(source.stem+'.mp4')
        stats=track_clip(source,0,count,weights,output,fps,960,.10,'0',Event(),lambda *a:None,
                         color_mode='any',small_ball_search=True,trajectory_mode='smooth',release_point=release)
        return output, stats['bounce_events']
    output,_ = run(phoenix,len(ordered),ordered[0]['fps'])
    score = score_phoenix(output)
    checks = []
    for case in cases:
        clip,events=run(KIT/case['file'],case['frames'],case['fps'],case['release'])
        checks.append({**contact_check(case,events),**contact_evidence(case,clip)})
    score.update(contacts=checks, matched_2frames_20px=sum(c.get('within_20px',False) for c in checks),
                 missed_in_time=sum(c.get('found_in_time') is False for c in checks),
                 false_bat_turn=any(c.get('false_turn_within_2_frames') for c in checks))
    print(name,{k:v for k,v in score.items() if k!='contacts'})
    return score

report = dict(models={},note='Phoenix is reused validation. Five reviewed contacts and one bat turn are regression checks only. No automatic promotion.')
for name,weights in [('COCO',base),('Round7',KIT/'round7.pt'),('Round8',candidate)]:
    report['models'][name]=compare(weights,name)
    write_json(RUN/'comparison.json',report)
    gc.collect()
    torch.cuda.empty_cache()
result=pack()
print('COMPARISON COMPLETE. Download the updated ZIP, check the download and turn off this GPU session.')
