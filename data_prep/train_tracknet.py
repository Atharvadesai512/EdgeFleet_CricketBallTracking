"""Optional RGB TrackNetV3 heatmap experiment. Writes a separate candidate only."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import sys

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from third_party.tracknet_v3.model import TrackNet


class Sequences(Dataset):
    def __init__(self,root,split,size,augment=False):
        self.root=root;self.size=size;self.augment=augment
        self.length=json.loads((root/"split.json").read_text())["seq_len"]
        runs=json.loads((root/"sequences.json").read_text())
        self.windows=[run["frames"][i:i+self.length] for run in runs if run["split"]==split
                      for i in range(len(run["frames"])-self.length+1)]

    def __len__(self): return len(self.windows)

    def __getitem__(self,index):
        width,height=self.size
        images=[];maps=[];points=[];visibility=[]
        flip=self.augment and random.random()<.5
        brightness=random.uniform(.8,1.2) if self.augment else 1
        yy,xx=np.mgrid[:height,:width]
        for row in self.windows[index]:
            image=cv2.imread(str(self.root/row["image"]))
            if image is None: raise ValueError(f"Cannot decode {row['image']}")
            image=cv2.cvtColor(cv2.resize(image,(width,height)),cv2.COLOR_BGR2RGB)
            image=np.clip(image.astype(np.float32)/255*brightness,0,1)
            target=np.zeros((height,width),np.float32);point=[0.,0.]
            if row["visible"]:
                x,y=row["point"];point=[x/row["width"]*width,y/row["height"]*height]
                target=np.exp(-((xx-point[0])**2+(yy-point[1])**2)/(2*2.**2)).astype(np.float32)
            if flip:
                image=image[:,::-1].copy();target=target[:,::-1].copy()
                if row["visible"]: point[0]=width-1-point[0]
            images.append(image.transpose(2,0,1));maps.append(target);points.append(point);visibility.append(row["visible"])
        return (torch.from_numpy(np.concatenate(images)),torch.from_numpy(np.stack(maps)),
                torch.tensor(points,dtype=torch.float32),torch.tensor(visibility))


def initialize(model,weights,backbone_only,validation_sources):
    if weights is None: return {"initialization":"random","training_source_keys":[]}
    checkpoint=torch.load(weights,map_location="cpu",weights_only=True)
    if set(checkpoint.get("training_source_keys",[]))&set(validation_sources):
        raise ValueError("Starting checkpoint was trained on the validation recording")
    state=checkpoint.get("model",checkpoint.get("state_dict"))
    if not isinstance(state,dict): raise ValueError("Expected a TrackNet tensor state dictionary")
    current=model.state_dict()
    compatible={key:value for key,value in state.items() if key in current and value.shape==current[key].shape}
    skipped=sorted(set(current)-set(compatible))
    if not compatible: raise ValueError("Checkpoint has no compatible TrackNet layers")
    if skipped and not backbone_only:
        raise ValueError("RGB/sequence configuration differs from checkpoint; use --backbone-only for explicitly partial transfer")
    model.load_state_dict(compatible,strict=not backbone_only)
    return {"initialization":str(weights),"skipped_layers":skipped,
            "training_source_keys":checkpoint.get("training_source_keys",[])}


def heatmap_loss(predicted,target):
    # Focal weighted BCE as used by the upstream TrackNetV3 WBCELoss.
    predicted=predicted.clamp(1e-6,1-1e-6)
    return (-(1-predicted)**2*target*predicted.log()
            -predicted**2*(1-target)*(1-predicted).log()).mean()


def train(args):
    if args.output.exists(): raise FileExistsError(f"Refusing to overwrite {args.output}")
    split=json.loads((args.dataset/"split.json").read_text())
    if not split["ready"]: raise ValueError("Need positive sequences in separate train/validation groups")
    if args.device!="cpu" and not torch.cuda.is_available():
        raise ValueError("No CUDA GPU detected. Install a CUDA PyTorch build on the training laptop")
    device=torch.device(args.device);random.seed(42);np.random.seed(42);torch.manual_seed(42)
    if device.type=="cpu": torch.set_num_threads(min(4,torch.get_num_threads()))
    size=(args.width,args.height)
    training=Sequences(args.dataset,"train",size,augment=True);validation=Sequences(args.dataset,"val",size)
    model=TrackNet(split["seq_len"]*3,split["seq_len"])
    lineage=initialize(model,args.init,args.backbone_only,split["val"]["source_keys"])
    model.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr)
    loaders={"train":DataLoader(training,batch_size=args.batch,shuffle=True,num_workers=0),
             "val":DataLoader(validation,batch_size=args.batch,shuffle=False,num_workers=0)}
    args.output.mkdir(parents=True)
    best=float("inf")
    training_sources=sorted(set(split["train"]["source_keys"])|set(lineage["training_source_keys"]))
    configuration={"seq_len":split["seq_len"],"bg_mode":"","width":args.width,"height":args.height,
                   "sigma":2.,"threshold":.5,"upstream_commit":split["upstream_commit"]}
    (args.output/"dataset_split.json").write_text(json.dumps(split,indent=2))
    (args.output/"initialization.json").write_text(json.dumps(lineage,indent=2))
    fields=["epoch","train_loss","val_loss","val_recall_5px","val_false_positive_rate"]
    with (args.output/"results.csv").open("w",newline="") as stream:
        log=csv.DictWriter(stream,fieldnames=fields);log.writeheader()
        for epoch in range(1,args.epochs+1):
            values={"epoch":epoch}
            for phase,loader in loaders.items():
                model.train(phase=="train");total=count=hits=positives=false_positives=negatives=0
                for images,targets,points,visible in loader:
                    images=images.to(device);targets=targets.to(device)
                    with torch.set_grad_enabled(phase=="train"):
                        prediction=model(images);loss=heatmap_loss(prediction,targets)
                        if phase=="train":
                            optimizer.zero_grad(set_to_none=True);loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
                    total+=float(loss.detach())*len(images);count+=len(images)
                    if phase=="val":
                        peaks,indices=prediction.detach().cpu().flatten(2).max(2)
                        locations=torch.stack([indices%args.width,indices//args.width],dim=-1).float()
                        distances=(locations-points).norm(dim=-1)
                        hits+=int(((peaks>=.5)&(distances<=5)&visible).sum())
                        positives+=int(visible.sum());negatives+=int((~visible).sum())
                        false_positives+=int(((peaks>=.5)&~visible).sum())
                values[phase+"_loss"]=total/max(1,count)
                if phase=="val":
                    values.update(val_recall_5px=hits/max(1,positives),
                                  val_false_positive_rate=false_positives/negatives if negatives else "")
            log.writerow(values);stream.flush();print(json.dumps(values),flush=True)
            checkpoint={"model":model.state_dict(),"param_dict":configuration,"epoch":epoch,
                        "training_source_keys":training_sources,"metrics":values}
            torch.save(checkpoint,args.output/"last.pt")
            if values["val_loss"]<best:
                best=values["val_loss"];torch.save(checkpoint,args.output/"best.pt")
    print("Candidate only. Compare on untouched full-flight clips before enabling in the app.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--init",type=Path)
    parser.add_argument("--backbone-only",action="store_true")
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--epochs",type=int,default=30)
    parser.add_argument("--batch",type=int,default=2)
    parser.add_argument("--width",type=int,default=512)
    parser.add_argument("--height",type=int,default=288)
    parser.add_argument("--lr",type=float,default=.0001)
    args=parser.parse_args()
    if args.width%8 or args.height%8 or min(args.width,args.height)<32 or args.epochs<1 or args.batch<1:
        parser.error("Use dimensions >=32 divisible by 8, and positive epochs/batch")
    train(args)


if __name__=="__main__": main()
