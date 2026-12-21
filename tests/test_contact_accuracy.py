"""Regressions for automatic contact location, first-turn selection and detection."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from backend import server
from data_prep.train_local_candidate import augment_cameras
from umpire.ball_appearance import visible_lower_edge
from umpire.ball_tracking import BallCandidateTracker
from umpire.bounce_review import find_bounces
from umpire.clip_decision import decide_clip_bounce
from umpire.detector import Detection, FullFrameFallback
from umpire.midline import MiddleLineCalibration
from umpire.online_bounce import OnlineBounce


def flight(bottoms):
    return [dict(frame=i, primary_id=1, observations=[
        dict(id=1, box=[145+2*i, y-10, 155+2*i, y], confidence=.85)])
        for i, y in enumerate(bottoms)]


class ContactAccuracyTests(unittest.TestCase):
    def test_visible_base_independent_of_hue(self):
        for color in [(20, 220, 220), (30, 25, 220), (240, 240, 240), (5, 5, 5)]:
            frame = np.full((120, 160, 3), (65, 105, 70), np.uint8)
            cv2.circle(frame, (69, 55), 9, color, -1)
            base = visible_lower_edge(frame, [55, 40, 85, 70])
            np.testing.assert_allclose(base, [69, 64], atol=1)

    def test_weak_contrast_clipping_and_lines_use_original_estimate(self):
        frame = np.full((90, 120, 3), 85, np.uint8)
        cv2.circle(frame, (50, 50), 8, (90, 88, 86), -1)
        box = [38, 38, 62, 62]
        self.assertIsNone(visible_lower_edge(frame, box))
        cv2.line(frame, (0, 50), (119, 50), (255, 255, 255), 8)
        self.assertIsNone(visible_lower_edge(frame, box))
        self.assertIsNone(visible_lower_edge(frame, [0, 38, 24, 62]))

    def test_refinement_preserves_fit_and_never_creates_bounce(self):
        rows = flight([20, 30, 40, 50, 60, 51, 42, 33])
        for i, row in enumerate(rows):
            item = row["observations"][0]
            item["visible_edge"] = [151+2*i, item["box"][3]-3]
        event, = find_bounces(rows, 30, 320)
        np.testing.assert_allclose(event["trajectory_point"], [158, 60])
        self.assertEqual(event["point"], [159, 57])
        live = OnlineBounce(None, 30, 320, 240)
        result, = [r for row in rows if (r := live.update(row))]
        self.assertEqual(result["point"], event["point"])
        for i, row in enumerate(rows):
            row["observations"][0]["box"] = [145+i, 10+i, 155+i, 20+i]
        self.assertFalse(find_bounces(rows, 30, 320))

    def test_second_bounce_on_continuous_path_cannot_replace_first(self):
        cal = MiddleLineCalibration(
            p1=[20, 100], p2=[300, 100], bowler_reference=[160, 20],
            release_point=[150, 20], batsman_point=[160, 210],
            pitch=[[20, 10], [300, 10], [300, 210], [20, 210]],
            image_size=[320, 240], verified=True, band_px=4).to_dict()
        rows = flight([20, 30, 40, 50, 60, 50, 40, 30, 35, 50, 65, 80, 95, 80, 65, 50])
        for row in rows[:7]:
            row["observations"][0]["confidence"] = .4
        events = find_bounces(rows, 60, 320)
        self.assertEqual([e["frame"] for e in events], [4, 12])
        self.assertGreater(events[1]["score"], events[0]["score"])
        result = decide_clip_bounce(cal, events, rows, 60, 320, 240)
        self.assertEqual((result["source_frame"], result["outcome"]), (4, "NO_BALL"))
        rows[8]["observations"] = []
        self.assertEqual(decide_clip_bounce(cal, events, rows, 60, 320, 240)["outcome"], "REVIEW")

    def test_one_step_dip_does_not_hide_later_rebound(self):
        rows = flight([30, 37, 35, 32, 30, 40, 50, 60, 70, 60, 50, 40])
        events = find_bounces(rows, 30, 320)
        self.assertEqual([e["frame"] for e in events], [1, 8])
        result = decide_clip_bounce(None, events, rows, 30, 320, 240)
        self.assertEqual(result["source_frame"], 8)
        live = OnlineBounce(None, 30, 320, 240)
        self.assertEqual([r["frame"] for row in rows if (r := live.update(row))], [8])

    def test_irregular_motion_review_cannot_make_a_ruling(self):
        xs = [240, 200, 180, 140, 120, 100, 80]
        ys = [50, 90, 110, 150, 140, 130, 120]
        rows = flight(ys)
        for row, x, y, frame in zip(rows, xs, ys, [0, 2, 3, 4, 5, 6, 7]):
            row["frame"] = frame
            row["observations"][0]["box"] = [x-5, y-10, x+5, y]
        event, = find_bounces(rows, 30, 320)
        self.assertEqual((event["method"], event["frame"]), ("spatial-reversal", 4))
        event.update(play_type="delivery", score=.99)
        cal = MiddleLineCalibration(p1=[20, 80], p2=[300, 80], bowler_reference=[160, 20],
                    pitch=[[20, 10], [300, 10], [300, 210], [20, 210]],
                    image_size=[320, 240], verified=True, band_px=3).to_dict()
        self.assertEqual(decide_clip_bounce(cal, [event], rows, 30, 320, 240)["outcome"], "REVIEW")

    def test_backup_detector_does_not_double_all_inference(self):
        first, second = Mock(), Mock()
        good = Detection(10, 10, 22, 22, .75)
        weak = Detection(10, 10, 22, 22, .12)
        detector = FullFrameFallback(first, second)
        first.detect.return_value = [good]
        self.assertEqual(detector.detect(None), [good])
        first.detect.return_value = []
        self.assertEqual(detector.detect(None, imgsz=416), [])
        second.detect.assert_not_called()
        second.detect.return_value = [weak]
        self.assertFalse(detector.detect(None))
        first.detect.return_value = [weak]
        second.detect.return_value = [good]
        self.assertEqual(detector.detect(None), [good])
        self.assertEqual((detector.retries, detector.recovered), (2, 1))

    def test_interrupted_rebound_is_offline_only_and_requires_continuity(self):
        for sign in (-1, 1):
            rows = flight([30, 44, 72, 86, 78])
            for row, frame in zip(rows, (0, 1, 3, 4, 5)):
                row["frame"] = frame
                x = 150 + sign*frame*10
                row["observations"][0]["box"][:3:2] = [x-5, x+5]
            event, = find_bounces(rows, 30, 320)
            self.assertEqual((event["method"], event["frame"]), ("interrupted-rebound", 4))
            self.assertFalse(find_bounces(rows, 30, 320, latest_only=True))
            event.update(play_type="delivery", score=1.)
            cal = MiddleLineCalibration(p1=[20, 140], p2=[300, 140], bowler_reference=[160, 20],
                        pitch=[[20, 10], [300, 10], [300, 210], [20, 210]],
                        image_size=[320, 240], verified=True, band_px=3).to_dict()
            self.assertEqual(decide_clip_bounce(cal, [event], rows, 30, 320, 240)["outcome"], "REVIEW")
            rows[-1]["observations"][0]["box"][:3:2] = [145, 155]
            self.assertFalse(find_bounces(rows, 30, 320))

    def test_primary_does_not_stay_on_a_stationary_sign(self):
        tracker = BallCandidateTracker(frame_width=640)
        for x in [50, 60, 70]:
            tracker.update([Detection(x, 40, x+10, 50, .8)])
        self.assertIsNotNone(tracker.primary_id)
        for _ in range(4):
            tracker.update([Detection(70, 40, 80, 50, .8)])
        self.assertIsNone(tracker.primary_id)

    def test_visible_turn_across_short_gaps_in_either_direction(self):
        for direction in (-1, 1):
            for scale in (1, 2):
                rows = []
                for f, t in enumerate([0, 1, 2, 4, 6, 7, 8]):
                    x = scale*(200+direction*10*t)
                    y = scale*(40+20*min(5.6,t)+3*max(0,t-5.6))
                    height = scale*(16 if t < 5 else 10)
                    box = [x-5*scale,y-height,x+5*scale,y]
                    rows.append(dict(frame=t, primary_id=1, observations=[
                        dict(id=1, box=box, confidence=.65, visible_edge=[x,y])]))
                event, = find_bounces(rows, 30, 400*scale)
                self.assertEqual(event["method"], "perspective-turn")
                self.assertEqual(event["frame_interval"], [5,6])
                self.assertEqual(event["frame"], 6)
                self.assertTrue(event["observed_at_frame"])
                np.testing.assert_allclose(event["point"], [scale*(200+direction*56), scale*152])
                # No colour evidence at one exposure means no spatial fallback.
                rows[3]["observations"][0].pop("visible_edge")
                self.assertFalse(find_bounces(rows, 30, 400*scale))

    def test_adaptive_requires_both_local_checkpoints(self):
        with TemporaryDirectory() as folder:
            parent, base, extra = [Path(folder)/name for name in ("parent.pt", "base.pt", "extra.pt")]
            with patch.dict(server.TRACKING_MODELS, {"round8-best":parent, "local-transfer":base}), \
                 patch.object(server, "CAMERA_VIEWS", extra):
                parent.write_bytes(b"parent")
                for path in (base, extra):
                    self.assertFalse(server.available_tracking_models()["adaptive"])
                    path.write_bytes(path.name.encode())
                    path.with_suffix(".training.json").write_text(json.dumps({
                        "checkpoint_sha256":server.source_key(path),
                        "starting_checkpoint_sha256":server.source_key(parent)}))
                self.assertTrue(server.available_tracking_models()["adaptive"])
                self.assertEqual(server._model_path("adaptive"), base.resolve())
                extra.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    server._model_path("adaptive")

    def test_extra_views_keep_labels_and_never_augment_validation(self):
        with TemporaryDirectory() as folder:
            data = Path(folder)
            for split in ("train", "val"):
                for kind in ("images", "labels"):
                    (data/kind/split).mkdir(parents=True)
                for stem, label in [("p", "0 0.9 0.5 0.2 0.2"), ("n", "")]:
                    cv2.imwrite(str(data/"images"/split/f"{stem}.jpg"), np.zeros((64,96,3),np.uint8))
                    (data/"labels"/split/f"{stem}.txt").write_text(label)
            self.assertEqual(augment_cameras(data), 2)
            self.assertFalse(list((data/"images/val").glob("view_*")))
            self.assertFalse((data/"labels/train/view_n.txt").read_text().strip())
            _, x, y, w, h = np.loadtxt(data/"labels/train/view_p.txt")
            self.assertAlmostEqual(x+w/2, 1)
            self.assertLessEqual(y+h/2, 1)
            self.assertGreaterEqual(y-h/2, 0)
