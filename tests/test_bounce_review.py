import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from backend.bounce_review_api import make_bounce_review_router
from umpire.bounce_review import find_bounces, review_bounds, draw_bounce_marker
from umpire.midline import MiddleLineCalibration


def rows_for(frames, curve):
    rows=[]
    for i in frames:
        x,y=curve(i)
        rows.append({"frame":i,"primary_id":1,"observations":[{
            "id":1,"box":[x-5,y-10,x+5,y],"confidence":.8}]})
    return rows


class BounceReviewTests(unittest.TestCase):
    def test_observed_bounce_and_uncertain_gap_have_source_intervals(self):
        curve=lambda i:(60+i*12,80+8*i if i<=8 else 144-6*(i-8))
        events=find_bounces(rows_for(range(17),curve),30,640)
        self.assertEqual(len(events),1)
        self.assertEqual(events[0]["frame"],8)
        self.assertAlmostEqual(events[0]["pivot_residual_px"],0.)
        self.assertEqual(events[0]["frame_interval"],[8,8])
        missing=rows_for([i for i in range(17) if i!=7],curve)
        events=find_bounces(missing,30,640)
        self.assertEqual(events[0]["frame_interval"],[7,8])
        self.assertEqual(events[0]["status"],"candidate")

    def test_straight_flight_apex_and_horizontal_turn_are_not_bounces(self):
        curves=[lambda i:(50+i*10,60+i*3),lambda i:(50+i*10,70+(i-8)**2),
                lambda i:(50+i*10 if i<=8 else 210-i*10,80+i*2)]
        for curve in curves:
            self.assertEqual(find_bounces(rows_for(range(17),curve),30,640),[])

    def test_bat_like_reversal_is_not_called_a_ground_bounce(self):
        curve=lambda i:(260-20*i if i<=8 else 100+30*(i-8),
                        80+8*i if i<=8 else 144-6*(i-8))
        self.assertEqual(find_bounces(rows_for(range(17),curve),30,640),[])

    def test_fractional_contact_is_not_displaced_by_frame_rounding(self):
        contact=8.35
        curve=lambda i:(60+i*20,150+8*(i-contact) if i<contact else 150-6*(i-contact))
        events=find_bounces(rows_for(range(18),curve),30,640)
        self.assertEqual(len(events),1)
        event=events[0]
        self.assertEqual(event["frame"],8)
        self.assertAlmostEqual(event["contact_frame_float"],contact,places=5)
        np.testing.assert_allclose(event["point"],[227,150],atol=.001)
        self.assertEqual(event["frame_interval"],[8,9])
        self.assertLess(event["contact_uncertainty_px"],14)

    def test_late_ball_acquisition_surfaces_sparse_turn_only_for_review(self):
        measurements=[(150,238,497),(152,229,526),(153,225,518),
                      (154,222,508),(155,218,499),(156,214,490)]
        rows=[{"frame":frame,"primary_id":7,"observations":[{"id":7,
               "box":[x-5,y-10,x+5,y],"confidence":.65}]}
              for frame,x,y in measurements]
        for candidate_rows in (rows, [row for row in rows if row["frame"] != 154]):
            events=find_bounces(candidate_rows,30,478)
            self.assertEqual(len(events),1)
            self.assertEqual((events[0]["frame"],events[0]["method"]),(152,"sparse-measured-turn"))
            self.assertEqual(events[0]["frame_interval"],[150,153])
            self.assertLess(events[0]["score"],.55)

    def test_small_marker_keeps_contact_pixels_visible(self):
        image=np.full((160,240,3),120,np.uint8)
        before=image[79:82,119:122].copy()
        draw_bounce_marker(image,{"point":[120,80],"status":"candidate"},label=False)
        np.testing.assert_array_equal(image[79:82,119:122],before)
        marked=np.any(image!=120,axis=2)
        ys,xs=np.where(marked)
        self.assertLessEqual(xs.max()-xs.min(),20)
        self.assertLessEqual(ys.max()-ys.min(),20)

    def test_crop_clamps_and_marker_uses_source_origin(self):
        bounds=review_bounds([635,475],4,640,480)
        self.assertEqual(bounds,[512,352,640,480])
        image=np.zeros((128,128,3),np.uint8)
        draw_bounce_marker(image,{"point":[580,410],"status":"candidate"},origin=(512,352),label=False)
        self.assertGreater(int(image[45:73,55:82].sum()),0)

    def test_exact_frame_steps_and_reviewed_point_survive_router_restart(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);source=root/"source.avi";runs=root/"runs";runs.mkdir()
            writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*"MJPG"),30,(640,480))
            for i in range(20): writer.write(np.full((480,640,3),i*10,np.uint8))
            writer.release()
            identity="a"*32
            trace=runs/f"ball_track_{identity}.tracks.jsonl"
            rows=rows_for(range(3,18),lambda i:(60+i*12,80+8*i if i<=10 else 160-6*(i-10)))
            trace.write_text("".join(json.dumps(r)+"\n" for r in rows))
            before=trace.read_bytes()
            cal=MiddleLineCalibration(p1=[5,140],p2=[635,140],bowler_reference=[300,40],
                pitch=[[5,20],[635,20],[635,400],[5,400]],image_size=[640,480],
                verified=True,band_px=6).to_dict()
            job={"status":"finished","video_id":source.as_posix(),"calibration":cal}
            settings=SimpleNamespace(video_dirs=str(root))
            def app_for():
                app=FastAPI();app.include_router(make_bounce_review_router(settings,lambda i:job,runs))
                @app.exception_handler(ValueError)
                async def invalid(request,exc): return JSONResponse({"detail":str(exc)},status_code=400)
                return app
            path=f"/api/umpire/tracking/{identity}"
            with TestClient(app_for()) as client:
                data=client.get(path+"/bounces").json()
                self.assertEqual(data["events"][0]["frame"],10)
                download=client.get(path+"/contact-frame?event_id=bounce-1")
                self.assertEqual(download.headers["x-source-frame"],"10")
                pixels=cv2.imdecode(np.frombuffer(download.content,np.uint8),cv2.IMREAD_COLOR)
                self.assertEqual(pixels.shape,(480,640,3))
                self.assertLess(np.max(np.abs(pixels.astype(int)-100)),3)
                payload={"event_id":"bounce-1","frame":10,"point":[180,160]}
                self.assertEqual(client.post(path+"/bounces",json=dict(payload,verified_verdict="LEGAL")).status_code,400)
                client.post(path+"/bounces",json=dict(payload,rejected=True)).raise_for_status()
                self.assertEqual(client.get(path+"/contact-frame?event_id=bounce-1").status_code,404)
                restored=client.post(path+"/bounces",json=dict(payload,restore=True)).json()
                self.assertEqual(restored["events"][0]["status"],"candidate")
                labeled=client.post(path+"/bounces",json=dict(payload,play_type="delivery",verified_verdict="LEGAL")).json()
                self.assertEqual(labeled["events"][0]["verified_verdict"],"LEGAL")
                for frame in (10,11,9,10):
                    r=client.get(path+"/bounce-frame",params={"frame":frame,"full":True})
                    self.assertEqual(r.status_code,200)
                    self.assertEqual(int(r.headers["x-source-frame"]),frame)
                    decoded=cv2.imdecode(np.frombuffer(r.content,np.uint8),cv2.IMREAD_COLOR)
                    self.assertAlmostEqual(float(decoded.mean()),frame*10,delta=2)
                self.assertEqual(client.get(path+"/bounce-frame",params={"frame":2}).status_code,400)
                self.assertEqual(client.get(path+"/bounce-frame",params={"frame":18}).status_code,400)
                self.assertEqual(client.get(path+"/bounce-frame",params={"frame":10,"event_id":"missing"}).status_code,404)
                saved=client.post(path+"/bounces",json={"event_id":"bounce-1","frame":11,"point":[200,160],"play_type":"delivery"}).json()
                self.assertEqual(saved["events"][0]["status"],"reviewed")
                self.assertEqual(saved["events"][0]["play_type"],"delivery")
                self.assertEqual(saved["decision"]["outcome"],"LEGAL")
                self.assertEqual(saved["decision"]["status"],"reviewed")
                second=client.post(path+"/bounces",json={"frame":13,"point":[200,90],"play_type":"delivery"}).json()
                self.assertEqual(second["decision"]["outcome"],"NO_BALL")
                self.assertEqual(second["decision"]["event_id"],second["saved_id"])
                self.assertEqual(client.get(path+"/bounces").json()["decision"]["outcome"],"REVIEW")
                chosen=client.get(path+"/bounces",params={"selected_event_id":"bounce-1"}).json()
                self.assertEqual(chosen["decision"]["outcome"],"LEGAL")
                preview=client.get(path+"/bounces",params={"selected_event_id":"bounce-1",
                                                        "play_type":"fielding"}).json()
                self.assertEqual(preview["decision"]["outcome_label"],"FIELDING PLAY")
                rejected=client.post(path+"/bounces",json={"event_id":"bounce-1","frame":11,
                    "point":[200,160],"play_type":"delivery","rejected":True}).json()
                self.assertEqual(rejected["events"][0]["status"],"rejected")
                self.assertEqual(rejected["decision"]["outcome"],"REVIEW")
                self.assertEqual(client.get(path+"/bounces").json()["decision"]["outcome"],"NO_BALL")
                restored=client.post(path+"/bounces",json={"event_id":"bounce-1","frame":11,
                    "point":[200,160],"play_type":"delivery","rejected":False}).json()
                self.assertEqual(restored["events"][0]["status"],"reviewed")
                self.assertEqual(client.get(path+"/bounces",params={"selected_event_id":"missing"}).status_code,404)
                self.assertEqual(client.post(path+"/bounces",json={"frame":10.5,"point":[200,160]}).status_code,422)
                self.assertEqual(client.post(path+"/bounces",json={"frame":10,"point":[200,160],"play_type":"unknown"}).status_code,422)
                self.assertEqual(client.post(path+"/bounces",json={"frame":10,"point":[900,160]}).status_code,400)
            with TestClient(app_for()) as client:
                event=client.get(path+"/bounces").json()["events"][0]
                self.assertEqual(event["frame"],11)
                self.assertEqual(event["point"],[200,160])
            self.assertEqual(trace.read_bytes(),before)


if __name__=="__main__": unittest.main()
