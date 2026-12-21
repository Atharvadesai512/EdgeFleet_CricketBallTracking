"""Saved trajectories can be redrawn without running the detector again."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from backend.server import _run_tracking_render
from umpire.bounce_review import overrides_path


class SavedRenderTests(unittest.TestCase):
    def test_saved_bounce_correction_is_copied_and_marked_from_contact_frame(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);source=root/"source.avi";trace=root/"saved.tracks.jsonl"
            writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*"MJPG"),30,(320,240))
            rows=[]
            for i in range(17):
                writer.write(np.zeros((240,320,3),np.uint8))
                x,y=40+i*9,70+8*i if i<=8 else 134-6*(i-8)
                rows.append({"frame":i,"primary_id":1,"observations":[{
                    "id":1,"box":[x-5,y-10,x+5,y],"confidence":.8}]})
            writer.release()
            trace.write_text("".join(json.dumps(r)+"\n" for r in rows))
            overrides_path(trace).write_text(json.dumps({"bounce-1":{"frame":8,"point":[260,190],"frame_interval":[8,8]}}))
            output=root/"corrected.mp4";job={"id":"bounce_test","trajectory_mode":"smooth"}
            with patch("backend.server.browser_video",return_value=output):
                _run_tracking_render(job,Event(),source,trace,output,{"fps":30,"width":320,"height":240})
            self.assertEqual(job["status"],"finished")
            self.assertEqual(job["bounce_events"][0]["status"],"reviewed")
            self.assertEqual(job["bounce_events"][0]["point"],[260,190])
            self.assertTrue(overrides_path(output.with_suffix(".tracks.jsonl")).is_file())
            cap=cv2.VideoCapture(str(output));before=after=None
            for i in range(9):
                ok,image=cap.read();self.assertTrue(ok)
                if i==7: before=image[174:207,244:277].copy()
                if i==8: after=image[174:207,244:277].copy()
            cap.release()
            self.assertLess(float(before[...,1].mean()),3)
            self.assertGreater(float(after[...,1].mean()),5)
            # Open-center ticks leave the contact point visible after encoding.
            self.assertLess(float(after[16,16].mean()),20)

    def test_redraw_uses_saved_boxes_and_preserves_detection_counts(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.avi"
            writer = cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*"MJPG"),30,(320,240))
            rows = []
            for i in range(7):
                image = np.zeros((240,320,3),np.uint8)
                x = 40+i*12
                cv2.circle(image,(x,80),5,(20,245,180),-1)
                writer.write(image)
                obs = [] if i==3 else [{"id":1,"box":[x-5,75,x+5,85],"confidence":.8}]
                rows.append({"frame":i,"observations":obs,"primary_id":1})
            writer.release()
            trace = root / "saved.tracks.jsonl"
            trace.write_text("".join(json.dumps(row)+"\n" for row in rows))
            original = trace.read_bytes()
            output = root / "result.mp4"
            job = {"id":"render_test", "trajectory_mode":"smooth", "candidate_detections":6}
            with patch("umpire.ball_tracking.YoloDetector",side_effect=AssertionError("Detector must not run")), \
                 patch("backend.server.browser_video",return_value=output):
                _run_tracking_render(job,Event(),source,trace,output,{"fps":30,"width":320,"height":240})
            self.assertEqual(job["status"],"finished")
            self.assertEqual(job["tracked_frames"],6)
            self.assertEqual(job["candidate_detections"],6)
            self.assertEqual(job["interpolated_positions"],1)
            self.assertEqual(trace.read_bytes(),original)
            self.assertTrue((root / "render_test.json").is_file())
            cap = cv2.VideoCapture(str(output))
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),7)
            cap.release()


if __name__ == "__main__":
    unittest.main()
