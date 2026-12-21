"""The prediction can inform review without overriding an unresolved call."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from backend.bounce_review_api import duplicate_predictions, matching_pitches, recording_gaps
from umpire.annotation_store import source_key
from umpire.bounce_review import find_bounces
from umpire.clip_decision import decide_clip_bounce
from umpire.midline import MiddleLineCalibration
from umpire.online_bounce import OnlineBounce


def pitch(line):
    return MiddleLineCalibration(
        p1=[20, line], p2=[180, line], pitch=[[20, 10], [180, 10], [180, 210], [20, 210]],
        bowler_reference=[100, 10], release_point=[100, 10], batsman_point=[100, 210],
        verified=True, image_size=[200, 220], band_px=4,
    ).to_dict()


def flight():
    rows = []
    for frame, y in enumerate([85, 95, 105, 115, 107, 99, 91]):
        x = 94+2*frame
        obs = dict(box=[x-5, y-10, x+5, y], visible_edge=[x, y], confidence=.8, id=1)
        rows.append(dict(frame=frame, primary_id=1, observations=[obs]))
    return rows


class ContactPredictionTests(unittest.TestCase):
    def test_lost_descent_outside_every_matching_pitch_is_not_a_delivery_gap(self):
        def descent(start):
            return [dict(frame=i, primary_id=1, observations=[
                dict(id=1, box=[98, start+5*i-4, 102, start+5*i], confidence=.8)])
                for i in range(6)]
        cal = pitch(110)
        other = dict(cal, pitch=[[20, 55], [180, 55], [180, 210], [20, 210]])
        rows = descent(15)
        self.assertEqual(recording_gaps(rows, [], 30, None, [other]), [])
        self.assertEqual(recording_gaps(rows, [], 30, None, [other, cal]),
                         [dict(track_id=1, last_frame=5)])
        self.assertEqual(len(recording_gaps(descent(80), [], 30, None, [cal, other])), 1)

    def test_box_fits_when_edge_extraction_is_unavailable(self):
        rows = flight()
        for row in rows:
            row["observations"][0].pop("visible_edge")
        events = find_bounces(rows, 60, 200)
        for line, expected in ((108, "LEGAL"), (122, "NO_BALL"), (115, None)):
            decision = decide_clip_bounce(pitch(line), events, rows, 60, 200, 220)
            self.assertEqual(decision["outcome"], "REVIEW")
            estimate = decision.get("prediction", {})
            self.assertEqual(estimate.get("outcome"), expected)
            if expected:
                self.assertEqual(estimate["basis"], "box_refits")
                self.assertEqual(estimate["refits"], 16)
                self.assertTrue(estimate["review_required"])
        rows[0]["observations"][0]["confidence"] = .11
        self.assertNotIn("prediction", decide_clip_bounce(pitch(108), events, rows, 60, 200, 220))

    def test_automatic_prediction_tracks_pitch_and_venue_rule_during_uncertainty(self):
        rows = flight()
        event, = find_bounces(rows, 60, 200)
        event.update(method="motion-supported-rebound", motion_samples=[], note="Check turn.")
        for review_only in (True, False):
            event.update(review_only=review_only, spatial_floor_px=30, contact_uncertainty_px=30)
            rows[-1]["fast_rebound"] = event
            for line, convention, expected in ((100, "review", "LEGAL"), (130, "review", "NO_BALL"),
                                               (115, "review", None), (115, "legal", "LEGAL"),
                                               (115, "no_ball", "NO_BALL")):
                with self.subTest(line=line, convention=convention, review_only=review_only):
                    cal = dict(pitch(line), line_convention=convention)
                    decision = decide_clip_bounce(cal, [event], rows, 60, 200, 220)
                    online = OnlineBounce(cal, 60, 200, 220)
                    live, = [c for row in rows if (c := online.update(row))]
                    self.assertEqual(live["confirmed_frame"], rows[-1]["frame"])
                    self.assertEqual(live["prediction"], decision.get("prediction"))
                    self.assertEqual(live["outcome"], "REVIEW")
                    self.assertEqual(decision["outcome"], "REVIEW")
                    prediction = live["prediction"] or {}
                    self.assertEqual(prediction.get("outcome"), expected)
                    if expected:
                        self.assertEqual(prediction["basis"], "estimated_contact")
                        self.assertTrue(prediction["review_required"])

    def test_no_guess_for_invalid_approach_contact_or_pitch(self):
        rows = flight()
        original, = find_bounces(rows, 60, 200)
        event = dict(original, method="motion-supported-rebound", motion_samples=[],
                     review_only=True, note="Check turn.")
        def prediction(events, cal=pitch(100)):
            return decide_clip_bounce(cal, events, rows, 60, 200, 220).get("prediction")
        self.assertEqual(prediction([dict(event, point=[10, 115])])["outcome"], "NO_BALL")
        self.assertIsNone(prediction([event], dict(pitch(100), verified=False)))
        self.assertIsNone(prediction([event], dict(pitch(100), image_size=[400, 440])))
        self.assertIsNone(prediction([event], pitch(65)))
        self.assertIsNone(prediction([event, dict(event, id="second", track_id=2)]))
        for change in (dict(status="rejected"), dict(play_type="fielding"), dict(likely_false=True),
                       dict(point=[-10, 115]), dict(point=[100, 215]), dict(method="interrupted-approach")):
            with self.subTest(change=change):
                self.assertIsNone(prediction([dict(event, **change)]))

    def test_only_exact_recordings_can_reuse_verified_pitch_and_must_agree(self):
        rows = flight()
        events = find_bounces(rows, 60, 200)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "new.mp4"
            source.write_bytes(b"same recording")
            job = dict(video_id="upload:new.mp4", source_sha256=source_key(source))
            def save(name, line, **changes):
                video = "upload:" + name + ".mp4"
                saved = dict(job, status="finished", video_id=video, calibration=dict(pitch(line), video=video))
                saved.update(changes)
                (root / (name * 32 + ".json")).write_text(json.dumps(saved))
            def matches(**changes):
                return matching_pitches(root, dict(job, **changes), source, [200, 220])
            def evaluate(play=None):
                return duplicate_predictions(matches(), events, rows, 60, 200, 220, "bounce-1", play)[1]
            save("a", 90)
            save("b", 95)
            save("c", 90)  # Repeated geometry counts once.
            save("d", 140, source_sha256="0"*64)
            save("e", 140, status="processing")
            self.assertEqual(len(matches()), 2)
            self.assertEqual(matches(use_calibration=False), [])
            self.assertEqual(matches(calibration=pitch(140)), [])
            self.assertEqual(matching_pitches(root, job, source, [100, 110]), [])
            result = evaluate()
            self.assertEqual(result["outcome"], "REVIEW")
            self.assertEqual(result["prediction"]["outcome"], "LEGAL")
            self.assertEqual(result["prediction"]["pitch_count"], 2)
            self.assertIsNone(evaluate("fielding"))
            save("f", 140)
            self.assertIsNone(evaluate())
            source.write_bytes(b"new camera view")
            self.assertEqual(matches(), [])
            self.assertEqual(matches(source_sha256=source_key(source)), [])

    def test_live_and_recorded_agree_on_clear_and_marginal_flights(self):
        rows = flight()
        events = find_bounces(rows, 60, 200)
        for line, expected, predicted in ((90, "LEGAL", "LEGAL"), (160, "NO_BALL", "NO_BALL"),
                                          (108, "REVIEW", "LEGAL"), (122, "REVIEW", "NO_BALL"),
                                          (115, "REVIEW", None)):
            with self.subTest(line=line):
                cal = pitch(line)
                decision = decide_clip_bounce(cal, events, rows, 60, 200, 220)
                online = OnlineBounce(cal, 60, 200, 220)
                contact, = [c for row in rows if (c := online.update(row))]
                for result in (contact, decision):
                    self.assertEqual(result["outcome"], expected)
                    estimate = result.get("prediction") or {}
                    self.assertEqual(estimate.get("outcome"), predicted)
                    if predicted and expected == "REVIEW":
                        self.assertEqual(estimate["refits"], 16)
                        self.assertTrue(estimate["review_required"])

    def test_block_estimate_for_missing_or_conflicting_evidence(self):
        rows = flight()
        event, = find_bounces(rows, 60, 200)
        def call(e=event, cal=pitch(108)):
            return decide_clip_bounce(cal, [e], rows, 60, 200, 220)
        self.assertIn("prediction", call())
        self.assertNotIn("prediction", call(dict(event, trajectory_point=[100, 93])))
        self.assertNotIn("prediction", call(dict(event, status="rejected")))
        self.assertNotIn("prediction", call(dict(event, play_type="fielding")))
        self.assertNotIn("prediction", call(dict(event, status="reviewed")))
        self.assertNotIn("prediction", call(cal=None))
        self.assertNotIn("prediction", call(cal=pitch(65)))  # First observation is past the line.
        rows[1]["observations"][0].pop("visible_edge")
        self.assertNotIn("prediction", call())

    def test_reversing_hand_before_release_requires_contiguous_forward_flight(self):
        cal = MiddleLineCalibration(
            p1=[70, 255], p2=[130, 255], pitch=[[70, 150], [130, 150], [130, 350], [70, 350]],
            bowler_reference=[100, 150], release_point=[100, 150], batsman_point=[100, 350],
            image_size=[200, 400], verified=True,
        ).to_dict()
        def decide(ys, gap=0):
            rows = [dict(frame=i+(gap if i > 8 else 0), primary_id=1, observations=[
                dict(id=1, confidence=.8, box=[95, y-5, 105, y+5])]) for i, y in enumerate(ys)]
            event = dict(frame=rows[-1]["frame"], id="bounce-1", status="candidate", track_id=1,
                         point=[100, 300], score=.9, contact_uncertainty_px=6)
            return decide_clip_bounce(cal, [event], rows, 60, 200, 400)
        forward = list(range(20, 301, 20))
        motion = [52, 48, 34, 26]+forward
        self.assertEqual(decide(motion)["outcome"], "LEGAL")
        self.assertEqual(decide(motion, gap=6)["outcome"], "REVIEW")
        self.assertEqual(decide(motion[:10]+[200, 100]+motion[10:])["outcome"], "REVIEW")
        self.assertEqual(decide(motion[:10]+[260, 300])["outcome"], "REVIEW")
