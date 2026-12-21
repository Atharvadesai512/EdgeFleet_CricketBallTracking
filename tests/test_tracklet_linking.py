import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from umpire.ball_search import recover_track_ends
from umpire.detector import Detection
from umpire.tracklet_linking import link_tracklets


def observation(identity,x,y=100):
    return {"id":identity,"box":[x-5,y-5,x+5,y+5],"confidence":.8}


def row(frame,identity=None,x=0,primary=None):
    return {"frame":frame,"observations":[] if identity is None else [observation(identity,x)],
            "primary_id":primary,"detections":[]}


class FullFlightTests(unittest.TestCase):
    def test_short_turn_links_identity_without_inventing_observations(self):
        rows=[row(0,1,100,1),row(1,1,120,1),row(2,1,140,1),row(3),
              row(4,2,100,1),row(5,2,80,1),row(6,2,60,2)]
        before=copy.deepcopy(rows)
        ids,links=link_tracklets(rows,{1,2},{1,2},30,1000)
        self.assertEqual(ids,{1})
        self.assertEqual(len(links),1)
        self.assertEqual(rows[-1]["primary_path_id"],1)
        self.assertEqual(rows[-1]["observations"][0]["id"],2)
        self.assertEqual(rows[-1]["observations"][0]["path_id"],1)
        self.assertEqual(rows[3]["observations"],[])
        self.assertEqual([o["box"] for r in before for o in r["observations"]],
                         [o["box"] for r in rows for o in r["observations"]])

    def test_long_gap_overlap_and_ambiguous_paths_stay_separate(self):
        for start in (1,9):
            rows=[row(i,1,100+i*20,1) for i in range(3)]
            rows += [row(start+i,2,140-i*20,2) for i in range(3)]
            _,links=link_tracklets(rows,{1,2},{1,2},30,1000)
            self.assertEqual(links,[])
        rows=[row(i,1,100+i*20,1) for i in range(3)]
        for i in range(4,7):
            r=row(i,2,100-(i-4)*20,2)
            r["observations"].append(observation(3,103-(i-4)*20))
            rows.append(r)
        _,links=link_tracklets(rows,{1,2,3},{1,2,3},30,1000)
        self.assertEqual(links,[])

    def test_forward_recovery_requires_confirmed_moving_measurements(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);source=root/"flight.avi";trace=root/"flight.jsonl"
            writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*"MJPG"),30,(320,240))
            for _ in range(9): writer.write(np.zeros((240,320,3),np.uint8))
            writer.release()
            initial=[row(i,1,80+i*10,1) if i<3 else row(i,primary=1) for i in range(9)]
            save=lambda: trace.write_text("".join(json.dumps(r)+"\n" for r in initial))
            search=Mock();search.color_mode="any"
            search._crop.side_effect=[[Detection(105,95,115,105,.8)],[],[],[],[]]
            save()
            self.assertEqual(recover_track_ends(source,trace,search,{1},30,Event()),0)
            self.assertEqual(sum(len(r["observations"]) for r in map(json.loads,trace.read_text().splitlines())),3)
            # A shot reverses direction; real detections can extend that path.
            candidates=[[Detection(x-5,95,x+5,105,.8)] for x in (85,70,55,40,25,15)]
            search._crop.side_effect=candidates
            save()
            recovered=recover_track_ends(source,trace,search,{1},30,Event())
            self.assertEqual(recovered,6)
            rows=list(map(json.loads,trace.read_text().splitlines()))
            self.assertEqual(rows[3]["observations"][0]["search"],"forward_crop")
            self.assertEqual(rows[-1]["observations"][0]["box"],[10,95,20,105])


if __name__=="__main__": unittest.main()
