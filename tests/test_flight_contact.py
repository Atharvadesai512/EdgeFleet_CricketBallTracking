"""Automatic contact detection from detector boxes, with no supplied contact labels."""
import unittest

from umpire.bounce_review import find_bounces
from umpire.clip_decision import decide_clip_bounce
from umpire.flight_contact import missing_rebounds
from umpire.midline import MiddleLineCalibration
from umpire.online_bounce import OnlineBounce


def rows_for(xs, ys, heights=None, scale=1):
    rows = []
    for frame, (x, y) in enumerate(zip(xs, ys)):
        h = heights[frame] if heights else 10
        box = [scale*v for v in (x-5, y-h/2, x+5, y+h/2)]
        rows.append(dict(frame=frame, primary_id=1,
                         observations=[dict(id=1, box=box, confidence=.73)]))
    return rows


def approaching(sign=1, scale=1):
    return rows_for([150+sign*x for x in (0, 4, 9, 15, 22, 30, 39)],
                    [25, 37, 52, 70, 91, 105, 109], [12, 12, 13, 14, 16, 10, 10], scale)


def pitch(line=65, scale=1):
    def p(x, y):
        return [x*scale, y*scale]
    return MiddleLineCalibration(
        p1=p(40, line), p2=p(260, line), bowler_reference=p(150, 15),
        pitch=[p(80, 15), p(220, 15), p(280, 210), p(20, 210)],
        release_point=p(150, 15), batsman_point=p(150, 210),
        image_size=p(300, 230), verified=True, band_px=4*scale).to_dict()


class FlightContactTests(unittest.TestCase):
    def test_short_flight_uses_motion_and_box_shape_live_and_recorded(self):
        for sign in (-1, 1):
            for scale in (1, 3):
                rows = approaching(sign, scale)
                for line, expected in [(65, "LEGAL"), (105, "REVIEW"), (150, "NO_BALL")]:
                    with self.subTest(sign=sign, scale=scale, line=line):
                        cal = pitch(line, scale)
                        args = (30, *cal["image_size"])
                        event, = find_bounces(rows, *args[:2])
                        self.assertEqual(event["method"], "short-rebound")
                        self.assertEqual(event["frame_interval"], [4, 5])
                        self.assertGreater(event["contact_frame_float"], 4)
                        self.assertLess(event["contact_frame_float"], 5)
                        self.assertEqual(decide_clip_bounce(cal, [event], rows, *args)["outcome"], expected)
                        live = OnlineBounce(cal, *args)
                        for row in rows[:-1]:
                            self.assertIsNone(live.update(row))
                        self.assertEqual(live.update(rows[-1])["outcome"], expected)

    def test_short_fit_rejects_freeze_gap_low_confidence_bat_and_constant_shape(self):
        for case in ("freeze", "gap", "weak", "bat", "shape", "switch"):
            with self.subTest(case=case):
                rows = approaching()
                last = rows[-1]["observations"][0]
                if case == "freeze":
                    rows[-1]["observations"] = rows[-2]["observations"]
                if case == "gap":
                    rows[-1]["frame"] += 2
                if case == "weak":
                    last["confidence"] = .11
                if case == "bat":
                    last["box"] = [100, 104, 110, 114]
                if case == "shape":
                    rows[4]["observations"][0]["box"] = [167, 86, 177, 96]
                if case == "switch":
                    last["id"] = 2
                events = find_bounces(rows, 30, 300)
                self.assertFalse(any(e["method"] == "short-rebound" for e in events))

    def test_uncalibrated_clip_returns_location_without_ruling(self):
        rows = approaching()
        events = find_bounces(rows, 30, 300)
        decision = decide_clip_bounce(None, events, rows, 30, 300, 230)
        self.assertEqual((decision["outcome"], decision["status"]), ("REVIEW", "location_only"))
        self.assertEqual(decision["source_frame"], events[0]["frame"])

    def test_return_on_same_track_cannot_create_a_new_delivery(self):
        rows = rows_for([150]*9, [25, 50, 95, 155, 176, 163, 151, 139, 130])
        event = dict(id="turn", track_id=1, point=[150, 135], frame=8, score=.9)
        self.assertTrue(decide_clip_bounce(pitch(), [event], rows, 30, 300, 230)["unverified_play"])

    def test_edited_replay_only_marks_a_candidate(self):
        xs = [100, 105, 110, 115, 120, 125, 130, 135]
        ys = [20, 29, 39, 51, 65, 71, 78, 86]
        rows = rows_for([x for x in xs for _ in range(2)], [y for y in ys for _ in range(2)])
        event, = find_bounces(rows, 30, 300)
        self.assertEqual((event["method"], event["frame_interval"]), ("replay-turn", [8, 9]))
        self.assertEqual(decide_clip_bounce(pitch(), [event], rows, 30, 300, 230)["outcome"], "REVIEW")
        self.assertEqual(find_bounces(rows_for([120]*16, [65]*16), 30, 300), [])

    def test_partial_turns_and_disappearing_tracks_are_not_automatic_calls(self):
        for xs, ys, method in [
            ([225, 245, 265, 285, 296], [40, 48, 56, 64, 58], "edge-turn"),
            ([150]*6, [25, 38, 51, 64, 62, 50], "terminal-reversal"),
        ]:
            rows = rows_for(xs, ys)
            event, = find_bounces(rows, 30, 300)
            self.assertEqual(event["method"], method)
            self.assertEqual(decide_clip_bounce(pitch(), [event], rows, 30, 300, 230)["outcome"], "REVIEW")
        rows = rows_for([150]*6, [20, 35, 50, 65, 80, 95])
        self.assertFalse(find_bounces(rows, 30, 300))
        self.assertEqual(missing_rebounds(rows, [], 30, pitch()), [{"track_id": 1, "last_frame": 5}])
