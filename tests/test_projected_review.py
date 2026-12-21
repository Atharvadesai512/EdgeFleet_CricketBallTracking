"""Independent synthetic checks for projected rules, sequence evidence and phase handling."""

import cv2
import numpy as np
import pytest

from umpire.ball_search import accelerating_target
from umpire.ball_tracking import BallCandidateTracker
from umpire.clip_decision import decide_clip_bounce, play_segment
from umpire.contact_sequence import evidence, missing_turn
from umpire.detector import Detection
from umpire.midline import MiddleLineCalibration
from umpire.pitch_alignment import PitchAlignment, check_preview, contact_geometry


def geometry():
    # The previous painted line and the image midpoint are both wrong.
    return MiddleLineCalibration(
        p1=[35, 180],
        p2=[285, 180],
        bowler_reference=[160, 20],
        release_point=[160, 20],
        batsman_point=[160, 220],
        pitch=[[120, 20], [200, 20], [280, 220], [40, 220]],
        image_size=[320, 240],
        verified=True,
        band_px=4,
    )


def event(y, x=160, **changes):
    return {
        "frame": 5,
        "id": "c",
        "point": [x, y],
        "track_id": 1,
        "score": 0.92,
        "method": "measured-descent-rebound",
        "frame_interval": [5, 5],
        "status": "candidate",
        "play_type": "delivery",
        **changes,
    }


def call(e):
    return decide_clip_bounce(
        geometry().for_tournament().to_dict(), [e], [], 30, 320, 240
    )


def test_projected_rule_does_not_mutate_a_past_calibration():
    original = geometry()
    projected = original.for_tournament()
    assert original.p1 == [35, 180] and not original.projected_rule
    # Top width 80, bottom width 240, so physical halfway is one quarter down.
    assert np.allclose(projected.p1, [100, 70])
    assert np.allclose(projected.p2, [220, 70])
    assert projected.normalized_ground_contact([160, 70]) == [0.5, 0.5]
    assert projected.line_convention == "no_ball"
    assert MiddleLineCalibration.from_dict(projected.to_dict()).projected_rule
    assert np.allclose(projected.for_tournament().p1, projected.p1)


@pytest.mark.parametrize(
    "x,y,status,outcome",
    [
        (160, 40, "candidate", "NO_BALL"),
        (160, 70, "reviewed", "NO_BALL"),
        (160, 70, "candidate", "REVIEW"),
        (160, 72, "candidate", "REVIEW"),
        (160, 76, "candidate", "REVIEW"),
        (160, 150, "candidate", "LEGAL"),
        (10, 150, "candidate", "NO_BALL"),
        (160, 230, "reviewed", "REVIEW"),
    ],
)
def test_rule_is_independent_of_the_track_score(x, y, status, outcome):
    assert call(event(y, x, status=status))["outcome"] == outcome


def test_contradictory_pitch_anchors_are_rejected():
    cal = geometry()
    cal.batsman_point = cal.release_point
    with pytest.raises(ValueError):
        cal.for_tournament()


def path(xs, ys):
    return [
        {
            "frame": i,
            "primary_id": 1,
            "observations": [
                {"id": 1, "box": [x - 5, y - 5, x + 5, y + 5], "confidence": 0.8}
            ],
        }
        for i, (x, y) in enumerate(zip(xs, ys, strict=True))
    ]


def test_delivery_return_and_post_bounce_shot_are_separate():
    cal = geometry().for_tournament()
    e = event(155, play_type="unsure")
    rows = path([160] * 10, [20, 45, 72, 98, 125, 150, 143, 138, 93, 48])
    segment = play_segment(cal, e, rows, 30)
    assert segment["phase"] == "delivery" and segment["shot_frame"] == 7
    returned = path([160] * 7, [216, 195, 174, 150, 132, 110, 90])
    assert play_segment(cal, e, returned, 30)["phase"] == "fielding_return"
    assert (
        decide_clip_bounce(cal.to_dict(), [e], returned, 30, 320, 240)["outcome"]
        == "REVIEW"
    )


def test_aligned_shifted_and_textureless_views():
    cal = geometry().for_tournament().to_dict()
    reference = np.random.default_rng(23).integers(
        0, 255, (240, 320, 3), dtype=np.uint8
    )
    guard = PitchAlignment(reference, cal)
    assert guard.check(reference) == "aligned"
    moved = np.roll(reference, 8, axis=1)
    assert guard.check(moved) == "moved"
    assert guard.check(np.zeros_like(reference)) == "unverified"
    assert call(event(150, alignment="moved"))["outcome"] == "REVIEW"
    preview = check_preview(
        {"outcome": "LEGAL", "prediction": {"outcome": "LEGAL"}}, guard, moved
    )
    assert preview["outcome"] == "REVIEW" and preview["prediction"] is None


def test_focused_prediction_is_bounded_and_never_fills_a_measurement():
    tracker = BallCandidateTracker(frame_width=640)
    for i, y in enumerate([28, 35, 44, 55]):
        tracker.update([Detection(100 + i, y - 5, 110 + i, y + 5, 0.91)])
    primary = tracker.tracks[0]
    assert accelerating_target(primary) is None
    tracker.update([])
    target = accelerating_target(primary)
    assert (
        target is not None and target[1] > primary.center[1] + 2 * primary.velocity[1]
    )
    assert len(primary.trail) == 4 and primary.missed == 1
    for _ in range(3):
        tracker.update([])
    assert accelerating_target(primary) is None


def test_reframed_pitch_is_checked_independently_on_both_sides():
    cal = geometry().for_tournament()
    rng = np.random.default_rng(45)
    reference = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
    guard = PitchAlignment(reference, cal.to_dict())
    pan = np.roll(reference, 10, axis=0)
    aligned = guard.measure(pan)
    assert aligned["alignment"] == "registered"
    assert np.allclose(contact_geometry(cal, aligned).p1, [100, 80])
    assert call(event(80, **aligned))["outcome"] == "REVIEW"
    assert call(event(155, **aligned))["outcome"] == "LEGAL"
    assert call(event(40, **aligned))["outcome"] == "NO_BALL"
    pan[208:, 250:] = 0
    partial = guard.measure(pan)
    assert partial["alignment"] == "estimated"
    decision = call(event(155, **partial))
    assert decision["outcome"] == "REVIEW"
    assert decision["prediction"]["review_required"]
    pan[55:105, 75:125] = 0
    assert guard.measure(pan)["pitch_motion"] is None
    assert (
        guard.measure(rng.integers(0, 255, reference.shape, dtype=np.uint8))[
            "pitch_motion"
        ]
        is None
    )
    assert np.allclose(cal.p1, [100, 70])


def test_zoom_registration_uses_the_transformed_halfway():
    cal = geometry().for_tournament()
    rng = np.random.default_rng(12)
    ref = cv2.GaussianBlur(
        rng.integers(0, 255, (240, 320, 3), dtype=np.uint8), (5, 5), 1
    )
    matrix = cv2.getRotationMatrix2D((160, 120), 0, 0.95)
    changed = cv2.warpAffine(ref, matrix, (320, 240))
    local = PitchAlignment(ref, cal.to_dict()).measure(changed)
    assert local["alignment"] == "registered"
    assert np.allclose(contact_geometry(cal, local).p1, [103, 72.5], atol=1)


def test_model_uses_relative_motion_and_rejects_unmeasured_gaps():
    def trajectory(offset=0, scale=1):
        data = path(range(70, 100, 5), [35, 45, 55, 65, 60, 55])
        points = []
        for row in data:
            o = row["observations"][0]
            o["box"] = [scale * v + offset for v in o["box"]]
            points.append((row["frame"] + offset, o))
        return points

    original = trajectory()
    summary = evidence(original)
    assert summary["score"] == evidence(trajectory(23, 2))["score"]
    assert summary["vertical_impulse"] > 0 and summary["edge_change"] > 0
    turn = missing_turn(original, 4)
    assert turn["frame"] == 3 and turn["review_only"]
    original[-1] = (20, original[-1][1])
    assert evidence(original) is None and missing_turn(original, 4) is None
