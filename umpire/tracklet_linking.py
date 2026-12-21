"""Conservative offline continuity through short bounce/shot interruptions.

Raw detector IDs and coordinates remain intact. path_id is a separate identity
layer; no missing observations are manufactured by joining tracklets.
"""
from __future__ import annotations

import json
import math
import numpy as np


def path_id(item):
    return item.get("path_id",item["id"])


def primary_path(row):
    return row.get("primary_path_id",row.get("primary_id"))


def _summary(points):
    centers=np.array([[(o["box"][0]+o["box"][2])/2,(o["box"][1]+o["box"][3])/2] for _,o in points])
    times=np.array([f for f,_ in points])
    speed=np.linalg.norm(np.diff(centers,axis=0)/np.diff(times)[:,None],axis=1)
    areas=[max(1,(o["box"][2]-o["box"][0])*(o["box"][3]-o["box"][1])) for _,o in points]
    return centers,speed,float(np.median(areas))


def link_tracklets(rows,confirmed_ids,displayed_ids,fps,width):
    tracks={}
    for row in rows:
        for item in row["observations"]:
            if item["id"] in confirmed_ids:
                tracks.setdefault(item["id"],{})[row["frame"]]=item
    points={i:sorted(p.items()) for i,p in tracks.items() if len(p)>=3}
    summaries={i:_summary(p) for i,p in points.items()}
    options=[]
    for a,pa in points.items():
        ca,sa,area_a=summaries[a]
        for b,pb in points.items():
            gap=pb[0][0]-pa[-1][0]
            if a==b or not 1<=gap<=max(2,round(fps*.12)):
                continue
            cb,sb,area_b=summaries[b]
            if max(area_a,area_b)/min(area_a,area_b)>4:
                continue
            va,vb=float(np.median(sa[-3:])),float(np.median(sb[:3]))
            if min(va,vb)<2 or max(va,vb)/max(1,min(va,vb))>8:
                continue
            distance=float(np.linalg.norm(cb[0]-ca[-1]))
            gate=min(width*.3,max(width*.025,max(va,vb)*gap*2.2+math.sqrt(max(area_a,area_b))*2))
            if distance>gate:
                continue
            cost=distance/gate+.1*abs(math.log(area_a/area_b))
            options.append((cost,a,b,gap))
    # A choice that has a similarly plausible alternative is left unjoined.
    viable=[]
    for cost,a,b,gap in options:
        alternatives=[c for c,x,y,_ in options if (x==a and y!=b) or (y==b and x!=a)]
        if alternatives and min(alternatives)-cost<.15:
            continue
        viable.append((cost,a,b,gap))
    parents={i:i for i in tracks};outgoing=set();incoming=set();links=[]
    def root(i):
        while parents[i]!=i: i=parents[i]
        return i
    for cost,a,b,gap in sorted(viable):
        if a in outgoing or b in incoming:
            continue
        parents[root(b)]=root(a);outgoing.add(a);incoming.add(b)
        links.append({"from_tracklet":a,"to_tracklet":b,"gap_frames":gap,"method":"short-gap-motion-size"})
    mapping={i:root(i) for i in tracks}
    visible={mapping.get(i,i) for i in displayed_ids}
    for row in rows:
        for item in row["observations"]:
            item["path_id"]=mapping.get(item["id"],item["id"])
        row["primary_path_id"]=mapping.get(row["primary_id"],row["primary_id"])
        if row["primary_path_id"] is None:
            measured={path_id(o) for o in row["observations"] if path_id(o) in visible}
            if len(measured)==1: row["primary_path_id"]=next(iter(measured))
    return visible,links


def link_trace(trace_path,confirmed_ids,displayed_ids,fps,width):
    rows=[json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    visible,links=link_tracklets(rows,confirmed_ids,displayed_ids,fps,width)
    temporary=trace_path.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(row)+"\n" for row in rows),encoding="utf-8")
    temporary.replace(trace_path)
    return visible,links
