"""Calibration must refer to the exact still the operator marked."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
from fastapi.testclient import TestClient
import numpy as np

from backend import server
from umpire.clip_decision import decide_clip_bounce
from umpire.midline import MiddleLineCalibration
from umpire.pitch_alignment import PitchAlignment,contact_geometry


class CalibrationRecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.video = root / "new.avi"
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
        try:
            for i in range(6):
                writer.write(np.full((120, 160, 3), i * 35, dtype=np.uint8))
        finally:
            writer.release()
        settings = replace(server.UMPIRE.settings, video_dirs="", calibration_dir=str(root))
        for change in (patch("umpire.live.UPLOAD_DIR", root),
                       patch.object(server.UMPIRE, "settings", settings),
                       patch.object(server, "views", {})):
            change.start()
            self.addCleanup(change.stop)
        self.client = TestClient(server.app, base_url="http://testserver/api/umpire/")
        self.addCleanup(self.client.close)
        self.video_id = "upload:new.avi"

    def save(self, **fields):
        payload = dict(video_id=self.video_id, verified=True, line=[[30, 55], [130, 55]],
                       pitch=[[30, 10], [130, 10], [130, 105], [30, 105]])
        return self.client.post("calibration", json={**payload, **fields})

    def capture(self, time_s):
        r = self.client.post("calibration/still", json=dict(video_id=self.video_id, time_s=time_s))
        self.assertEqual(r.status_code, 200, r.text)
        meta = r.json()
        return dict(reference_frame=meta["frame"], frame_key=meta["frame_key"])

    def test_restart_between_capture_display_and_save(self):
        for time_s in (0, .4):
            with self.subTest(time=time_s):
                ref = self.capture(time_s)
                self.assertEqual(ref["reference_frame"], round(time_s * 10))
                server.views.clear()
                r = self.client.get("calibration/still.jpg", params=dict(video_id=self.video_id, **ref))
                self.assertEqual(r.status_code, 200)
                frame = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
                self.assertAlmostEqual(frame.mean(), ref["reference_frame"] * 35, delta=2)
                server.views.clear()
                saved = self.save(**ref)
                self.assertEqual(saved.status_code, 200, saved.text)
                server.views.clear()
                state = self.client.post("select", json=dict(video_id=self.video_id)).json()
                self.assertEqual(state["calibration"]["reference_frame"], ref["reference_frame"])
                self.assertTrue(state["calibration"]["verified"])

    def test_other_capture_cannot_silently_change_reference(self):
        ref = self.capture(.3)
        self.capture(.5)
        self.assertEqual(self.save(**ref).json()["reference_frame"], 3)

    def test_reject_unbound_changed_or_mismatched_frame(self):
        self.assertEqual(self.save().status_code, 400)
        ref = self.capture(.2)
        self.assertEqual(self.save(reference_frame=2).status_code, 400)
        self.assertEqual(self.save(**{**ref, "reference_frame": 1}).status_code, 400)
        other = self.video.with_name("other.avi")
        other.write_bytes(self.video.read_bytes())
        self.assertEqual(self.save(**ref, video_id="upload:other.avi").status_code, 400)
        self.video.write_bytes(other.read_bytes() + b"changed")
        result = self.save(**ref)
        self.assertEqual(result.status_code, 400)
        self.assertIn("changed", result.json()["detail"])

    def test_older_client_can_save_a_current_capture(self):
        self.capture(.2)
        self.assertEqual(self.save().json()["reference_frame"], 2)

    def test_operator_line_survives_save_reload_and_tracking_without_projection(self):
        # Exercise job creation without writing a tracking run to the operator's library.
        reference = self.capture(.2)
        contact = dict(frame=3, point=[80, 61], id="turn", track_id=1, status="candidate",
                       play_type="delivery", method="measured-descent-rebound", score=.95)
        for line, expected in [([[30, 27], [130, 31]], "LEGAL"), ([[30, 91], [130, 95]], "NO_BALL")]:
            response = self.save(**reference, venue_line_confirmed=True, line=line)
            self.assertEqual(response.status_code, 200, response.text)
            server.views.clear()
            job = self.tracking_request()
            self.assertEqual(job["rule_basis"], "manual_line")
            saved = job["calibration"]
            self.assertEqual([saved["p1"], saved["p2"]], line)
            self.assertEqual(saved["reference_frame"], 2)
            self.assertFalse(saved["projected_rule"])
            self.assertEqual(saved["line_convention"], "no_ball")
            decision = decide_clip_bounce(saved, [contact], [], 10, 160, 120)
            self.assertEqual(decision["outcome"], expected)
            on_line = dict(contact, point=[80, (line[0][1]+line[1][1])/2])
            self.assertEqual(decide_clip_bounce(saved, [on_line], [], 10, 160, 120)["outcome"], "REVIEW")
            on_line.update(status="reviewed")
            self.assertEqual(decide_clip_bounce(saved, [on_line], [], 10, 160, 120)["outcome"], "NO_BALL")

    def tracking_request(self):
        with (patch.object(server, "tracking_jobs", {}), patch.object(server, "tracking_cancels", {}),
              patch.object(server, "Thread"), patch.object(server, "learning"),
              patch.object(server, "tracking_profile", return_value=(self.video, {"version":"test","filter":None})),
              patch.object(Path, "write_text"), patch.object(Path, "mkdir")):
            response = self.client.post("tracking", json=dict(video_id=self.video_id, start_s=0, end_s=.6))
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_unconfirmed_line_cannot_trigger_a_ruling_or_replace_a_confirmed_line(self):
        ref = self.capture(.2)
        self.assertEqual(self.save(**ref).status_code, 200)
        job = self.tracking_request()
        self.assertEqual(job["rule_basis"], "tracking_only")
        self.assertIsNone(job["calibration"])
        self.assertIn("no-ball line", job["calibration_issue"])
        self.assertEqual(self.save(**ref, venue_line_confirmed=True).status_code, 200)
        self.assertEqual(self.save(**ref, line=[[30,40],[130,40]]).status_code, 400)
        self.assertEqual(self.save(**ref, venue_line_confirmed=True, line=[[30,3],[130,4]]).status_code, 400)
        self.assertEqual(self.tracking_request()["calibration"]["p1"], [30,55])

    def test_camera_motion_follows_line_without_overwriting_operator_points(self):
        saved = self.save(**self.capture(.2), venue_line_confirmed=True).json()
        ref = np.random.default_rng(9).integers(0,255,(120,160,3),dtype=np.uint8)
        guard = PitchAlignment(ref, saved)
        self.assertEqual(guard.measure(ref)["alignment"], "aligned")
        changed = guard.measure(np.roll(ref, 8, axis=0))
        self.assertEqual(changed["alignment"],"registered")
        cal=MiddleLineCalibration.from_dict(saved)
        adjusted=contact_geometry(cal,changed)
        np.testing.assert_allclose(adjusted.p1,[30,63],atol=.2)
        np.testing.assert_allclose(adjusted.p2,[130,63],atol=.2)
        self.assertEqual(cal.p1,[30,55])
        self.assertEqual(adjusted.line_revision,cal.line_revision)
        self.assertEqual(guard.measure(np.zeros_like(ref))["alignment"],"unverified")
