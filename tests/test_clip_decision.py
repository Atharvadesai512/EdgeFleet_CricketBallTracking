import unittest

from umpire.clip_decision import decide_clip_bounce
from umpire.midline import MiddleLineCalibration


def calibration():
    return MiddleLineCalibration(p1=[40, 50], p2=[160, 50], bowler_reference=[100, 20],
                                 pitch=[[40, 10], [160, 10], [160, 100], [40, 100]],
                                 image_size=[200, 120], verified=True, band_px=6).to_dict()


def candidate(point, *, score=.9, interval=(10, 10), status="candidate", play_type="delivery"):
    return {"id": "bounce-1", "frame": 10, "point": point, "score": score,
            "frame_interval": list(interval), "fit_uncertainty_px": 2,
            "contact_uncertainty_px": 4, "status": status, "play_type": play_type}


class ClipDecisionTests(unittest.TestCase):
    def test_fit_that_misses_the_withheld_ball_cannot_settle_close_call(self):
        event = dict(candidate([100, 66]), timing_displacements=[[0, 4], [0, -5]],
                     contact_uncertainty_px=5, spatial_floor_px=4)
        self.assertEqual(self.decide([event])["outcome"], "LEGAL")
        event["pivot_residual_px"] = 10
        self.assertEqual(self.decide([event])["outcome"], "REVIEW")
        event["status"] = "reviewed"
        self.assertEqual(self.decide([event])["outcome"], "LEGAL")

    def test_timing_uncertainty_is_projected_across_each_boundary(self):
        event = dict(candidate([100, 72]), spatial_floor_px=4, contact_uncertainty_px=30,
                     timing_displacements=[[30, 2], [23, -3]])
        self.assertEqual(self.decide([event])["outcome"], "LEGAL")
        self.assertEqual(self.decide([dict(event, point=[55, 72])])["outcome"], "REVIEW")
        event["timing_displacements"] = [[2, 30], [3, -23]]
        self.assertEqual(self.decide([event])["outcome"], "REVIEW")
        del event["timing_displacements"]
        self.assertEqual(self.decide([event])["outcome"], "REVIEW")

    def test_tied_exposures_cover_the_separation_across_each_line(self):
        event = dict(candidate([100, 72]), spatial_floor_px=4, contact_uncertainty_px=30,
                     timing_displacements=[[3, 2], [2, -3]], edge_displacement=[30, 0])
        self.assertEqual(self.decide([event])["outcome"], "LEGAL")
        self.assertEqual(self.decide([dict(event, point=[55, 72])])["outcome"], "REVIEW")
        self.assertEqual(self.decide([dict(event, edge_displacement=[0, 30])])["outcome"], "REVIEW")

    def test_clear_middle_line_does_not_hide_close_sideline(self):
        result = self.decide([candidate([45, 80])])
        self.assertEqual((result["outcome"], result["evidence_level"]), ("LEGAL", "marginal"))
        self.assertIn("sideline", result["reason"])
        self.assertLess(result["confidence_score"], 65)

    def decide(self, events, cal=None):
        return decide_clip_bounce(calibration() if cal is None else cal, events, [], 30, 200, 120)

    def test_clear_first_bounce_and_sideline(self):
        fair = self.decide([candidate([100, 80])])
        self.assertEqual((fair["outcome"], fair["status"]), ("LEGAL", "provisional"))
        self.assertGreater(fair["contact_uncertainty_px"], 0)
        self.assertEqual(self.decide([candidate([100, 20])])["outcome"], "NO_BALL")
        self.assertEqual(self.decide([candidate([180, 80])])["outcome"], "NO_BALL")

    def test_boundary_and_missing_evidence_remain_unresolved(self):
        self.assertEqual(self.decide([candidate([100, 53])])["outcome"], "REVIEW")
        self.assertEqual(self.decide([candidate([100, 80], interval=(7, 11))])["outcome"], "REVIEW")
        self.assertEqual(self.decide([candidate([100, 80], score=.2)])["outcome"], "REVIEW")
        self.assertEqual(self.decide([])["outcome"], "REVIEW")
        self.assertEqual(self.decide([candidate([100, 80]), candidate([100, 20])])["outcome"], "REVIEW")
        self.assertEqual(decide_clip_bounce(None, [candidate([100, 80])], [], 30, 200, 120)["outcome"], "REVIEW")
        wrong_size = calibration();wrong_size["image_size"] = [1920, 1080]
        self.assertEqual(self.decide([candidate([100, 80])], wrong_size)["outcome"], "REVIEW")

    def test_reviewer_selected_contact_takes_precedence_over_other_candidates(self):
        events = [candidate([100, 20]), {**candidate([100, 80], status="reviewed"), "id":"manual-2"}]
        decision = self.decide(events)
        self.assertEqual((decision["outcome"], decision["status"], decision["event_id"]),
                         ("LEGAL", "reviewed", "manual-2"))

    def test_explicit_selection_resolves_multiple_reviewed_deliveries(self):
        events = [candidate([100, 20], status="reviewed"),
                  {**candidate([100, 80], status="reviewed"), "id":"bounce-2", "frame":30}]
        self.assertEqual(self.decide(events)["outcome"], "REVIEW")
        decision = decide_clip_bounce(calibration(), events, [], 30, 200, 120,
                                      selected_event_id="bounce-2")
        self.assertEqual((decision["outcome"],decision["event_id"],decision["source_frame"]),
                         ("LEGAL","bounce-2",30))
        self.assertGreater(decision["confidence_score"],50)
        self.assertEqual(decision["confidence_basis"],"geometric_clearance_not_model_probability")
        throw = decide_clip_bounce(calibration(),events,[],30,200,120,
                                   selected_event_id="bounce-2",play_type_override="fielding")
        self.assertEqual(throw["outcome_label"],"FIELDING PLAY")

    def test_unverified_throw_cannot_trigger_no_ball(self):
        cal = calibration()
        cal["release_point"] = [100, 10]
        cal["batsman_point"] = [100, 90]
        event = {**candidate([180, 20], play_type="unsure"), "track_id": 7}
        rows = [{"frame": frame, "observations": [{"path_id": 7,
                 "box": [x-2, 18, x+2, 22]}]}
                for frame, x in enumerate((170, 173, 176, 180), start=7)]
        decision = decide_clip_bounce(cal, [event], rows, 30, 200, 120)
        self.assertEqual((decision["outcome"], decision["status"]), ("REVIEW", "unresolved"))
        self.assertIn("fielder throw", decision["reason"])

    def test_measured_bowler_release_can_support_provisional_call(self):
        cal = calibration()
        cal["release_point"] = [100, 10]
        cal["batsman_point"] = [100, 90]
        event = {**candidate([100, 80], play_type="unsure"), "track_id": 7}
        rows = [{"frame": frame, "observations": [{"path_id": 7,
                 "box": [98, y-2, 102, y+2]}]}
                for frame, y in enumerate((12, 20, 30, 40), start=7)]
        decision = decide_clip_bounce(cal, [event], rows, 30, 200, 120)
        self.assertEqual((decision["outcome"], decision["status"]), ("LEGAL", "provisional"))

    def test_reviewed_fielding_throw_has_no_delivery_call(self):
        event = candidate([180, 20], status="reviewed", play_type="fielding")
        decision = self.decide([event])
        self.assertEqual((decision["outcome"], decision["status"], decision["outcome_label"]),
                         ("REVIEW", "excluded", "FIELDING PLAY"))

    def test_delayed_first_detection_still_supports_clear_bowler_side_bounce(self):
        cal = MiddleLineCalibration(
            p1=[349, 459], p2=[659, 471], bowler_reference=[591, 349],
            release_point=[591, 349], batsman_point=[309, 699],
            pitch=[[514, 351], [668, 348], [615, 715], [4, 682]],
            image_size=[1280, 720], verified=True, band_px=6).to_dict()
        positions = [(632, 535, 219), (634, 528, 227), (635, 525, 233),
                     (636, 522, 240), (640, 503, 285), (643, 483, 344),
                     (646, 456, 427)]
        rows = [{"frame": frame, "observations": [{"path_id": 1,
                 "box": [x-6, y-6, x+6, y+6]}]}
                for frame, x, y in positions]
        event = {"id": "bounce-1", "track_id": 1, "frame": 646,
                 "point": [460, 435], "score": .885,
                 "frame_interval": [645, 646], "fit_uncertainty_px": 1,
                 "contact_uncertainty_px": 15.31, "status": "candidate"}
        decision = decide_clip_bounce(cal, [event], rows, 30, 1280, 720)
        self.assertEqual((decision["outcome"], decision["status"]),
                         ("NO_BALL", "provisional"))


if __name__ == "__main__":
    unittest.main()
