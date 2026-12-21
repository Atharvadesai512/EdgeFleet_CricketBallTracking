"""Regressions for the causal tracking path and its decision safeguards."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from umpire.ball_tracking import BallCandidateTracker, track_clip
from umpire.ball_search import AdaptiveBallSearch
from umpire.bounce_review import find_bounces
from umpire.camera_tracking import CameraTracking
from umpire.clip_decision import decide_clip_bounce, separate_delivery_calls
from umpire.detector import Detection
from umpire.midline import MiddleLineCalibration
from umpire.online_bounce import OnlineBounce


def pitch():
    return MiddleLineCalibration(
        p1=[40, 100], p2=[280, 100], bowler_reference=[160, 20],
        release_point=[160, 20], batsman_point=[160, 200],
        pitch=[[40, 20], [280, 20], [280, 200], [40, 200]],
        image_size=[320, 240], verified=True, band_px=5,
    ).to_dict()


def observations(bottoms, horizontal=1):
    rows = []
    for i, bottom in enumerate(bottoms):
        x = 160 + i * horizontal
        obs = [] if bottom is None else [
            dict(id=1, box=[x-5, bottom-10, x+5, bottom], confidence=.85)]
        rows.append(dict(frame=i, primary_id=1 if i >= 2 else None, observations=obs))
    return rows


def stream(rows):
    tracker = OnlineBounce(pitch(), 60, 320, 240)
    return [result for row in rows if (result := tracker.update(row))]


class OnlineTests(unittest.TestCase):
    def test_separate_approaches_with_an_interrupted_turn(self):
        first = observations([20, 30, 40, 50, 60, 50, 40, 30])
        second = observations([20, 33, 48, 66, 87, 90], horizontal=4)
        third = observations([20, 50, 80, 110, 140, 130, 120, 110])
        for identity, group in enumerate((first, second, third), 1):
            for row in group:
                row["frame"] += 90 * (identity - 1)
                row["observations"][0]["id"] = identity
                row["primary_id"] = identity
        rows = first + second + third
        events = find_bounces(rows, 60, 320)
        self.assertEqual([e["frame"] for e in events], [4, 94, 184])
        self.assertEqual(events[1]["method"], "interrupted-approach")
        self.assertEqual(stream(second), [])
        def calls():
            return separate_delivery_calls(pitch(), events, rows, 60, 320, 240)
        self.assertEqual([d["outcome"] for d in calls().values()], ["NO_BALL", "REVIEW", "LEGAL"])
        events[0]["play_type"] = "fielding"
        self.assertEqual(list(calls()), ["bounce-2", "bounce-3"])
        events[0].pop("play_type")
        events[1]["track_id"] = 1
        self.assertFalse(calls())
        events[1]["track_id"] = 2
        events[1]["status"] = "reviewed"
        self.assertFalse(calls())

    def test_gradual_perspective_growth_but_not_sudden_change_at_turn(self):
        for xs, expected in [([0, 6, 13, 21, 30, 41, 54], True),
                             ([0, 6, 13, 20, 33, 45, 57], False)]:
            rows = observations([30, 50, 70, 90, 92, 94, 96])
            for row, x in zip(rows, xs):
                box = row["observations"][0]["box"]
                box[0], box[2] = 100 + x, 110 + x
            events = find_bounces(rows, 30, 320)
            self.assertEqual(any(e["method"] == "projected-slowdown" for e in events), expected)

    def test_lime_contrast_exception_requires_continued_sideways_motion(self):
        tracker = BallCandidateTracker(frame_width=400)
        for x, y in [(205, 80), (195, 110), (185, 140)]:
            tracker.update([Detection(x-8, y-8, x+8, y+8, .8)])
        self.assertTrue(tracker.motion_supported(Detection(167, 132, 183, 148, .5)))
        self.assertFalse(tracker.motion_supported(Detection(167, 132, 183, 148, .2)))
        self.assertFalse(tracker.motion_supported(Detection(187, 132, 203, 148, .5)))

    def test_sustained_sideways_acceleration_can_be_a_bat_deflection(self):
        for sign in (-1, 1):
            for hidden in (True, False):
                for speed, expected in ((5, "NO_BALL"), (11, "REVIEW")):
                    with self.subTest(direction=sign, hidden=hidden, speed=speed):
                        rows = observations([20, 30, 40, 50, None if hidden else 60, 52, 44, 36, 28])
                        for i, row in enumerate(rows):
                            if row["observations"]:
                                x = 160 + sign * (i - 4) * (5 if i < 4 else speed)
                                box = row["observations"][0]["box"]
                                box[0], box[2] = x - 5, x + 5
                        result, = stream(rows)
                        self.assertEqual((result["frame"], result["outcome"]), (4, expected))
                        event, = find_bounces(rows, 60, 320)
                        event.pop("pivot_frame")  # Older saved tracks omit this.
                        decision = decide_clip_bounce(pitch(), [event], rows, 60, 320, 240)
                        self.assertEqual(decision["outcome"], expected)
                        if expected == "REVIEW":
                            self.assertIn("bat deflection", decision["reason"])
                            event.update(status="reviewed", play_type="delivery")
                            reviewed = decide_clip_bounce(pitch(), [event], rows, 60, 320, 240)
                            self.assertEqual(reviewed["outcome"], "NO_BALL")

    def test_perspective_calls_generalize_to_mirrors_scales_and_both_sides(self):
        for sign in (-1, 1):
            for scale in (1, 2):
                def point(x, y):
                    return [(200 + sign*x)*scale, y*scale]

                cal = MiddleLineCalibration(
                    p1=point(-120,120), p2=point(120,120), bowler_reference=point(-75,15),
                    release_point=point(-75,15), batsman_point=point(75,225),
                    pitch=[point(-150,15), point(0,15), point(150,225), point(0,225)],
                    verified=True, image_size=[400*scale,260*scale], band_px=4*scale).to_dict()
                for height, expected in [(90,"NO_BALL"), (120,"REVIEW"), (170,"LEGAL")]:
                    with self.subTest(direction=sign, scale=scale, height=height):
                        rows = []
                        for i in range(-3, 4):
                            x, y = point((height-120)/1.4 + 8*i, height + (23 if i<0 else 2)*i)
                            box = [x-5*scale, y-10*scale, x+5*scale, y]
                            rows.append(dict(frame=i+20, primary_id=1,
                                             observations=[dict(id=1,box=box,confidence=.8)]))
                        w, h = cal["image_size"]
                        online = OnlineBounce(cal, 30, w, h)
                        for row in rows[:-1]:
                            self.assertIsNone(online.update(row))
                        decision = online.update(rows[-1])
                        self.assertEqual(decision["outcome"], expected)
                        self.assertEqual((decision["frame"], decision["confirmed_frame"]), (20,23))
                        events = find_bounces(rows, 30, w)
                        self.assertEqual(events[0]["method"], "projected-slowdown")
                        # Earlier unrelated contact behind the bowler stays selectable.
                        other = dict(events[0], id="other", track_id=3, frame=2, point=point(-60,-50))
                        def decide(options, **kw):
                            return decide_clip_bounce(cal, options, rows, 30, w, h, **kw)
                        result = decide([other, *events])
                        self.assertEqual(result["outcome"],expected)
                        self.assertEqual(result["event_id"],events[0]["id"])
                        self.assertEqual(decide([other,*events],selected_event_id="other")["outcome"],"REVIEW")
                        other["point"] = point(0, 114)
                        self.assertEqual(decide([other,*events])["outcome"],"REVIEW")
                        rows[-1]["observations"] = []
                        self.assertEqual(decide(events)["outcome"], "REVIEW")

    def test_secondary_search_only_accepts_motion_matched_measurements(self):
        frame = np.zeros((300, 400, 3),dtype=np.uint8)
        tracker = BallCandidateTracker(frame_width=400)
        for x in (145,155,165):
            tracker.update([Detection(x-5,145,x+5,155,.8)])
        main, rescue = Mock(), Mock()
        search = AdaptiveBallSearch(main, "any", recovery=rescue)
        main.detect.return_value = [Detection(170,145,180,155,.8)]
        search.detect(frame, tracker)
        rescue.detect.assert_not_called()
        main.detect.return_value = []
        rescue.detect.return_value = [Detection(91,91,101,101,.6), Detection(134,87,144,97,.9)]
        found = search.detect(frame, tracker)
        self.assertEqual(len(found),1)
        self.assertAlmostEqual(found[0].center[0],175,delta=3)
        self.assertEqual(search.stats["recovery_detector_calls"],1)
        tracker.update([])
        tracker.update([])
        search.detect(frame, tracker)
        self.assertEqual(rescue.detect.call_count,1)

    def test_partial_box_at_exit_stays_on_the_outgoing_flight_only(self):
        for left, same in [(992, True), (700, False)]:
            tracker = BallCandidateTracker(frame_width=1000)
            for x in (left-120, left-80, left-40):
                tracker.update([Detection(x-25, 40, x+25, 60, .8)])
            identity = tracker.primary_id
            self.assertIsNotNone(identity)
            partial = Detection(left, 42, left+8, 58, .7)
            self.assertEqual(tracker.update([partial])[0].track_id == identity, same)

    def test_three_rebound_samples_emit_one_early_no_ball(self):
        rows = observations([20, 30, 40, 50, 60, 50, 40, 30, 40, 50, 60, 70, 60, 50, 40])
        self.assertFalse(stream(rows[:7]))
        result, = stream(rows)
        self.assertEqual(result["outcome"], "NO_BALL")
        self.assertEqual((result["frame"], result["confirmed_frame"]), (4, 7))
        self.assertEqual(result["source_delay_ms"], 50)

    def test_fair_delivery_and_uncertain_line(self):
        for height, expected in [(140, "LEGAL"), (100, "REVIEW"), (116, "REVIEW")]:
            rows = observations([20, 40, 60, height-20, height, height-10, height-20, height-30])
            self.assertEqual(stream(rows)[0]["outcome"], expected)

    def test_end_of_pitch_warmup_and_vertical_slowdown_need_review(self):
        rows = observations([-25, -15, -5, 5, 15, 10, 5, 0])
        self.assertEqual(stream(rows)[0]["outcome"], "REVIEW")
        rows = observations([25, 40, 55, 70, 85, 87, 89, 91], horizontal=6)
        event, = find_bounces(rows, 60, 320)
        self.assertEqual(event["method"], "projected-slowdown")
        self.assertEqual(stream(rows)[0]["outcome"], "REVIEW")

    def test_no_decision_from_full_toss_freeze_spike_or_camera_gap(self):
        for bottoms in ([20, 30, 40, 50, 60, 70, 80, 90],
                        [20, 30, 40, 50, 60, 60, 60, 60],
                        [20, 30, 40, 50, 140, 50, 40, 30],
                        [20, 30, 40, 50, 60] + [None]*10 + [50, 40, 30]):
            self.assertEqual(stream(observations(bottoms)), [])

    def test_camera_backlog_is_one_frame_and_stop_discards_it(self):
        worker = CameraTracking(pitch(), 60, "unused.pt", "cpu", "any", False)
        worker.submit(0, 0)
        worker.submit(0, 0)
        self.assertEqual(worker.snapshot()["warmup_skipped"], 1)
        worker.state["status"] = "running"
        for i in range(100):
            worker.submit(i/60, i)
        self.assertEqual(worker.pending, (101, 99/60, 99))
        self.assertEqual(worker.snapshot()["dropped"], 100)
        worker.stop()
        worker.submit(2, 100)
        self.assertIsNone(worker.pending)

    def test_camera_worker_measures_and_marks_contact_without_mutating_capture(self):
        worker = CameraTracking(pitch(), 60, __file__, "cpu", "any", False)
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        with patch("umpire.camera_tracking.tracking_detector") as detector:
            detector.return_value.detect.side_effect = [[]] + [
                [Detection(155+i, y-10, 165+i, y, .85)]
                for i, y in enumerate([20, 30, 40, 50, 60, 50, 40, 30])]
            worker.start()
            try:
                for i in range(8):
                    worker.submit(time.monotonic(), image)
                    deadline = time.monotonic() + 2
                    while worker.snapshot()["processed"] <= i and time.monotonic() < deadline:
                        if not worker.active:
                            self.fail(str(worker.snapshot()))
                        time.sleep(.002)
                state = worker.snapshot()
                self.assertEqual(state["contact"]["outcome"], "NO_BALL")
                self.assertEqual(state["contact"]["confirmed_frame"], 7)
                preview = cv2.imdecode(np.frombuffer(worker.preview_jpeg(), np.uint8), cv2.IMREAD_COLOR)
                self.assertGreater(preview.max(), 100)
                self.assertFalse(image.any())
            finally:
                worker.stop()
        self.assertIsNone(worker.preview_jpeg())

    def test_only_an_independently_verified_eof_can_be_trimmed(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            # A clean independent decode permits even a large metadata-only
            # tail. A failed or longer decode must not hide a missing frame.
            for metadata, end, verified in [(10, 10, 7), (10, 8, 7), (10, 9, 7), (16, 16, 7),
                                             (11, 11, 11), (15, 8, 15), (10, 8, None), (8, 8, 8)]:
                cap = Mock()
                cap.open.return_value = False
                cap.get.side_effect = {cv2.CAP_PROP_FRAME_WIDTH: 320,
                                       cv2.CAP_PROP_FRAME_HEIGHT: 240,
                                       cv2.CAP_PROP_FRAME_COUNT: metadata}.__getitem__
                cap.read.side_effect = [(True, np.zeros((240, 320, 3), np.uint8))]*7 + [(False, None)]
                with patch("umpire.ball_tracking.cv2.VideoCapture", return_value=cap), \
                        patch("umpire.ball_tracking.source_frame_count", return_value=verified), \
                        patch("umpire.ball_tracking.tracking_detector") as detector, \
                        patch("umpire.ball_tracking.render_tracking_clip", return_value=(0, {})):
                    detector.return_value.detect.return_value = []
                    def run():
                        return track_clip(root/"test.mp4", 0, end, root/"weights.pt",
                                          root/"out.mp4", 60, 960, .1, "cpu", Event(),
                                          lambda *args: None, small_ball_search=False)
                    if verified == 7:
                        result = run()
                        self.assertEqual(result["missing_tail_frames"], end - 7)
                        self.assertEqual(result["processed_frames"], 7)
                        trace = (root/"out.tracks.jsonl").read_text().splitlines()
                        self.assertEqual(json.loads(trace[-1])["frame"], 6)
                    else:
                        with self.assertRaisesRegex(ValueError, "Could not decode source frame 7"):
                            run()
