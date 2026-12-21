"""Check the same visual evidence in the live and saved review paths."""
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from umpire.ball_tracking import BallCandidateTracker, measure_frame
from umpire.bounce_review import find_bounces
from umpire.clip_decision import decide_clip_bounce
from umpire.detector import Detection
from umpire.midline import MiddleLineCalibration, projected_halfway
from umpire.online_bounce import OnlineBounce
from umpire.visual_flight import lost_approaches, visual_turns


def pitch(line=90):
    return MiddleLineCalibration(
        p1=[30, line], p2=[290, line], bowler_reference=[160, 20],
        release_point=[160, 20], batsman_point=[160, 250],
        pitch=[[30, 20], [290, 20], [290, 250], [30, 250]],
        image_size=[320, 270], verified=True, band_px=4,
    ).to_dict()


def flight(sign=1, confidence=.7):
    rows = []
    for i, y in enumerate([25, 40, 55]):
        rows.append(dict(frame=i, primary_id=1, observations=[
            dict(id=1, confidence=.8, box=[155, y-5, 165, y+5])]))
    for i, (y, h) in enumerate(zip([70, 96, 126, 159, 165, 172], [16, 17, 18, 10, 10, 11])):
        x = 160 + sign*i*2
        for held in (False, True):
            frame = len(rows)
            observed = i in (0, 3, 4) and not held
            spot = dict(frame=frame, id=1, held=held, colour=True, spot=[x, y, 9, h],
                        detector_id=1 if observed else None,
                        detector_confidence=confidence if observed else None)
            obs = [dict(id=1, confidence=confidence, box=[x-5, y-h/2, x+5, y+h/2])] if observed else []
            rows.append(dict(frame=frame, observations=obs, primary_id=1, flight=spot))
    return rows


class FlightTests(unittest.TestCase):
    def test_perspective_can_reverse_an_image_midpoint_call(self):
        rows = flight()
        events = find_bounces(rows, 60, 320)
        cal = pitch(198)
        cal["pitch"] = [[136, 130], [184, 130], [280, 266], [40, 266]]
        cal["p1"], cal["p2"] = [88, 198], [232, 198]
        def call():
            return decide_clip_bounce(cal, events, rows, 60, 320, 270)
        self.assertEqual(call()["outcome"], "REVIEW")
        self.assertIn("halfway", call()["reason"])
        self.assertNotIn("prediction", call())
        self.assertEqual(call()["line_comparison"]["marked"]["outcome"], "NO_BALL")
        self.assertEqual(call()["line_comparison"]["halfway"]["outcome"], "REVIEW")
        self.assertFalse(cal.get("venue_line_confirmed"))
        cal["venue_line_confirmed"] = True
        self.assertEqual(call()["outcome"], "NO_BALL")
        cal["venue_line_confirmed"] = False
        cal["p1"], cal["p2"] = projected_halfway(cal["pitch"])
        for point in (cal["p1"], cal["p2"]):
            self.assertAlmostEqual(MiddleLineCalibration.from_dict(cal).normalized_ground_contact(point)[1], .5)
        self.assertEqual(call()["outcome"], "REVIEW")  # Only 11 px from the physical halfway line.
        with self.assertRaises(ValueError):
            projected_halfway([[0, 0]]*4)

    def test_late_slowdown_in_mirrored_views(self):
        for sign in (-1, 1):
            rows = flight(sign)
            events = find_bounces(rows, 60, 320)
            event, = events
            self.assertEqual(event["method"], "visual-slowdown")
            self.assertEqual(event["frame_interval"], [9, 10])
            self.assertEqual(event["point"], [160+6*sign, 164])
            self.assertEqual(event["evidence_frames"], [3, 5, 7, 9, 11, 13])
            for line, outcome in ((90, "LEGAL"), (165, "REVIEW"), (222, "NO_BALL")):
                cal = pitch(line)
                result = decide_clip_bounce(cal, events, rows, 60, 320, 270)
                self.assertEqual(result["outcome"], outcome, result)
                online = OnlineBounce(cal, 60, 320, 270)
                call, = [ev for row in rows if (ev := online.update(row))]
                self.assertEqual((call["frame"], call["confirmed_frame"], call["outcome"]),
                                 (9, 13, outcome))
            self.assertEqual(decide_clip_bounce(None, events, rows, 60, 320, 270)["status"], "location_only")

    def test_weak_or_single_rise_cannot_authorize_a_call(self):
        rows = flight(confidence=.12)
        events = find_bounces(rows, 60, 320)
        self.assertEqual(events[0]["method"], "visual-slowdown")
        self.assertEqual(decide_clip_bounce(pitch(), events, rows, 60, 320, 270)["outcome"], "REVIEW")
        rows = flight()[:12]
        rows[-1]["flight"]["spot"][1] = 149
        events = find_bounces(rows, 60, 320)
        self.assertEqual(events[0]["method"], "visual-reversal")
        self.assertEqual(decide_clip_bounce(pitch(), events, rows, 60, 320, 270)["outcome"], "REVIEW")

    def test_insufficient_evidence(self):
        rows = flight()
        for row in rows[9:]:
            row["flight"]["segment"] = 9
        self.assertFalse(list(visual_turns(rows, 60)))
        for field, value in (("held", True), ("colour", False), ("spot", [230, 172, 9, 11]),
                             ("spot", [170, 193, 9, 11])):
            rows = flight()
            rows[13]["flight"][field] = value
            self.assertFalse(list(visual_turns(rows, 60)))
        rows = flight()
        for row in rows[9:]:
            row["flight"]["detector_id"] = None
        self.assertFalse(list(visual_turns(rows, 60)))

    def test_interrupted_descent_is_not_a_call(self):
        rows = flight()[:12]
        for i, row in enumerate(rows[3::2]):
            sample = row["flight"]
            sample["spot"] = [160, 60 + 20*i, 10, 10]
            sample.update(detector_id=1, detector_confidence=.7)
        self.assertEqual(list(lost_approaches(rows, 60, MiddleLineCalibration.from_dict(pitch()))),
                         [dict(track_id=1, last_frame=11)])
        self.assertFalse(list(visual_turns(rows, 60)))

    def test_warning_after_tracking_loss_is_separate_from_a_contact(self):
        for reacquired in (False, True):
            tracker = OnlineBounce(pitch(), 60, 320, 270)
            notices = []
            for i in range(55):
                obs = []
                if i < 7 or reacquired and i == 12:
                    y = 40 + 12*i
                    obs.append(dict(id=1 if i < 7 else 2, confidence=.8,
                                    box=[155, y-5, 165, y+5]))
                self.assertIsNone(tracker.update(dict(frame=i, primary_id=obs[0]["id"] if obs else None,
                                                       observations=obs)))
                gap = tracker.interrupted()
                if gap:
                    self.assertGreaterEqual(i, 24)
                    notices.append(gap)
            self.assertEqual(notices, [] if reacquired else [dict(track_id=1, last_frame=6)])

    def test_pixels_can_extend_a_track_but_never_create_a_training_box(self):
        tracker = BallCandidateTracker(frame_width=320)
        search = Mock(color_mode="any")
        def measure(index, detect=True, visible=True):
            image = np.zeros((270, 320, 3), np.uint8)
            y = 30+12*index
            if visible:
                cv2.circle(image, (160, y), 5, (0, 255, 255), -1)
            search.detect.return_value = [Detection(155, y-5, 165, y+5, .85)] if detect else []
            return measure_frame(image, index, search, tracker)
        self.assertNotIn("flight", measure(0, False))
        for index in range(1, 6):
            measure(index)
        follow = measure(6, False)
        self.assertEqual(follow["flight"]["spot"][:2], (160, 102))
        self.assertIsNone(follow["flight"]["detector_id"])
        self.assertFalse(follow["observations"])
        self.assertNotIn("flight", measure(7, False, False))
        self.assertNotIn("flight", measure(9, False))

    def test_weak_sideways_jump_after_repeated_frames(self):
        tracker = BallCandidateTracker(frame_width=720)
        for x, y in [(150, 100), (151, 120), (152, 145), (152, 145), (152, 145)]:
            original = tracker.update([Detection(x-7, y-7, x+7, y+7, .8)])[0]
        self.assertTrue(original.confirmed)
        other = tracker.update([Detection(178, 113, 192, 127, .12)])[0]
        self.assertNotEqual(original.track_id, other.track_id)
