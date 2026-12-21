"""Freeze exact frame labels into contiguous, recording-separated RGB sequences."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from umpire.annotation_store import AnnotationStore


def sequence_runs(rows,seq_len):
    sources=defaultdict(dict)
    groups={}
    for row in rows:
        if not row.get("frame_exact"):
            continue
        source=row["source_key"]
        group=row.get("group") or source
        if source in groups and groups[source]!=group:
            raise ValueError("One source has conflicting recording groups")
        groups[source]=group
        sources[source][row["frame"]]=row
    runs=[]
    for source,frames in sorted(sources.items()):
        current=[]
        for frame,row in sorted(frames.items()):
            if current and (frame!=current[-1]["frame"]+1 or
                            (row["width"],row["height"])!=(current[-1]["width"],current[-1]["height"])):
                if len(current)>=seq_len: runs.append(current)
                current=[]
            current.append(row)
        if len(current)>=seq_len: runs.append(current)
    return runs


def export_sequences(labels:Path,output:Path,seq_len=3):
    if seq_len<2: raise ValueError("Use at least two consecutive source frames")
    if output.exists(): raise FileExistsError(f"Refusing to overwrite {output}")
    store=AnnotationStore(labels)
    rows=store.records()
    exact=[r for r in rows if r.get("frame_exact")]
    training,validation,split=store.split(exact)
    # Adjacent-frame validation would overstate generalization for this model.
    if split["mode"] not in {"source_groups","locked_source_groups"}:
        raise ValueError("Label consecutive frames from at least two independent recording groups first")
    output.mkdir(parents=True)
    summary={"seq_len":seq_len,"mode":"recording_groups","excluded_inexact_frames":len(rows)-len(exact),
             "upstream_commit":"6eda442ada1740573f200f836d93edc9a541ee86","bg_mode":"",
             "message":"Pilot dataset only. Add full-flight sequences from more recordings and keep a third untouched test group."}
    exported=[]
    for name,items in (("train",training),("val",validation)):
        runs=sequence_runs(items,seq_len)
        windows=positive_windows=0
        for run in runs:
            for index in range(len(run)-seq_len+1):
                windows+=1
                positive_windows+=any(r["kind"]=="ball" for r in run[index:index+seq_len])
            key=hashlib.sha256(f"{run[0]['source_key']}:{run[0]['frame']}".encode()).hexdigest()[:16]
            frames=[]
            for row in run:
                image=labels/row["image"]
                if not image.is_file(): raise FileNotFoundError(image)
                relative=Path("images")/name/(row["id"]+image.suffix)
                (output/relative).parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(image,output/relative)
                box=row["box_px"]
                frames.append({"frame":row["frame"],"image":relative.as_posix(),"visible":row["kind"]=="ball",
                               "point":[(box[0]+box[2])/2,(box[1]+box[3])/2] if box else None,
                               "width":row["width"],"height":row["height"]})
            exported.append({"id":key,"split":name,"source_key":run[0]["source_key"],
                             "group":run[0].get("group") or run[0]["source_key"],"frames":frames})
        summary[name]={"runs":len(runs),"windows":windows,"positive_windows":positive_windows,
                       "frames":sum(len(r) for r in runs),"longest_run":max((len(r) for r in runs),default=0),
                       "source_keys":sorted({r[0]["source_key"] for r in runs})}
    summary["ready"]=all(summary[s]["positive_windows"]>0 for s in ("train","val"))
    (output/"sequences.json").write_text(json.dumps(exported,indent=2),encoding="utf-8")
    (output/"split.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels",type=Path,default=Path("datasets/ball_annotations"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--seq-len",type=int,default=3)
    args=parser.parse_args()
    print(json.dumps(export_sequences(args.labels,args.output,args.seq_len),indent=2))


if __name__=="__main__": main()
