"""Independent camera and ball movement must have different effects on DRS."""

import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from backend.bounce_review_api import make_bounce_review_router
from umpire.annotation_store import source_key
from umpire.ball_search import AdaptiveBallSearch
from umpire.ball_tracking import BallCandidateTracker, measure_frame
from umpire.bounce_review import find_bounces
from umpire.clip_decision import decide_clip_bounce
from umpire.detector import Detection
from umpire.flight_net import FlightDetector
from umpire.midline import MiddleLineCalibration
from umpire.online_bounce import OnlineBounce
from umpire.pitch_alignment import (
    PitchAlignment,
    contact_geometry,
    marker_at_view,
    warp_points,
)


def calibration(y=117):
    return MiddleLineCalibration(
        p1=[30, y],
        p2=[290, y],
        bowler_reference=[160, 30],
        release_point=[160, 30],
        batsman_point=[160, 216],
        image_size=[320, 240],
        pitch=[[30, 30], [290, 30], [290, 216], [30, 216]],
        line_convention="no_ball",
        venue_line_confirmed=True,
        verified=True,
    )


def pan(dy):
    return {
        "alignment": "registered",
        "pitch_motion": {"matrix": [[1, 0, 0], [0, 1, dy], [0, 0, 1]], "error_px": 1},
    }


def trajectory(ball, motion):
    rows = []
    for frame, (y, dy) in enumerate(zip(ball, motion)):
        x = 150 + frame * 2
        obs = {"id": 1, "box": [x - 5, y + dy - 10, x + 5, y + dy], "confidence": 0.9}
        rows.append(
            {
                "frame": frame,
                "primary_id": 1,
                "observations": [obs],
                "pitch_view": pan(dy),
            }
        )
    return rows


def test_motion_compensation_removes_false_turn_and_recovers_hidden_bounce():
    # Only the camera changes direction.
    motion = [0, 6, 12, 18, 24, 10, -4, -18, -32]
    rows = trajectory(range(40, 85, 5), motion)
    assert not [
        e
        for e in find_bounces(rows, 30, 320)
        if e["method"] == "measured-descent-rebound"
    ]
    # Downward pan hides the reversal in raw pixels.
    rows = trajectory([40, 50, 60, 70, 80, 72, 64, 56, 48], range(0, 90, 10))
    original = json.dumps(rows)
    (event,) = find_bounces(rows, 30, 320)
    assert event["camera_compensated"] and event["frame"] == 4
    np.testing.assert_allclose(event["point"], [158, 120], atol=0.01)
    assert json.dumps(rows) == original
    online = OnlineBounce(calibration().to_dict(), 30, 320, 240)
    (call,) = [c for r in rows if (c := online.update(r))]
    assert call["pitch_motion"]["matrix"][1][2] == 40
    assert call["confirmed_frame"] > call["frame"] and call["outcome"] == "NO_BALL"
    np.testing.assert_allclose(marker_at_view(call, pan(70))["point"], [158, 150])
    assert marker_at_view(call, {"alignment": "unverified"}) is None


def test_projective_registration_changes_the_call_without_changing_the_line():
    cal = calibration()
    rng = np.random.default_rng(106)
    ref = rng.integers(0, 255, (240, 320, 3), np.uint8)
    original = cal.to_dict()
    guard = PitchAlignment(ref, original)
    transform = np.array([[1.01, 0.02, 1], [-0.02, 1.02, 14], [0.00009, -0.00006, 1]])
    moved = cv2.warpPerspective(ref, transform, (320, 240))
    event = {
        "id": "hit",
        "status": "reviewed",
        "frame": 5,
        "point": [160, 85],
        "play_type": "delivery",
        "score": 0.9,
    }
    view = guard.measure(moved)
    assert view["alignment"] == "registered"
    local = contact_geometry(cal, view)
    np.testing.assert_allclose(
        [local.p1, local.p2], warp_points([cal.p1, cal.p2], transform), atol=1.0
    )
    assert original == cal.to_dict()
    cut = guard.measure(rng.integers(0, 255, ref.shape, np.uint8))
    assert cut["alignment"] == "unverified"
    assert (
        decide_clip_bounce(original, [dict(event, **cut)], [], 30, 320, 240)["outcome"]
        == "REVIEW"
    )
    assert guard.measure(ref)["alignment"] == "aligned"


def test_release_crop_tracks_the_current_frame_and_cuts_clear_the_search_hint():
    ref = np.random.default_rng(54).integers(0, 255, (240, 320, 3), np.uint8)
    guard = PitchAlignment(ref, calibration().to_dict())
    detector = Mock()
    detector.detect.return_value = []
    search = AdaptiveBallSearch(detector, "any")
    tracker = BallCandidateTracker(frame_width=320)
    search._crop = Mock(return_value=[])
    row = measure_frame(np.roll(ref, 9, axis=0), 0, search, tracker, guard)
    assert row["pitch_view"]["alignment"] == "registered"
    np.testing.assert_allclose(search._crop.call_args.args[1], [160, 39], atol=0.3)
    missing = measure_frame(np.zeros_like(ref), 1, search, tracker, guard)
    assert missing["pitch_view"]["alignment"] == "unverified"
    assert tracker.release_point is None and search.release_point is None


def test_recheck_saved_contact_uses_current_line_and_never_the_reviewers_verdict(
    tmp_path,
):
    source = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(
        str(source), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240)
    )
    for i in range(9):
        writer.write(np.full((240, 320, 3), i * 20, np.uint8))
    writer.release()
    key = "9" * 32
    trace = tmp_path / f"ball_track_{key}.tracks.jsonl"
    rows = trajectory([40, 55, 70, 85, 100, 91, 82, 73, 64], [0] * 9)
    for row in rows:
        del row["pitch_view"]
    trace.write_text("".join(json.dumps(r) + "\n" for r in rows))
    snapshot = trace.read_bytes()
    job = {
        "status": "finished",
        "video_id": source.as_posix(),
        "source_sha256": source_key(source),
        "rule_basis": "tracking_only",
        "calibration": None,
        "bounce_events": find_bounces(rows, 30, 320),
    }
    app = FastAPI()
    app.include_router(
        make_bounce_review_router(
            SimpleNamespace(video_dirs=str(tmp_path)), lambda _: job, tmp_path
        )
    )

    @app.exception_handler(ValueError)
    async def invalid(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    url = f"/api/umpire/tracking/{key}/bounces"
    path = tmp_path / "line.json"
    with (
        patch("backend.bounce_review_api.calibration_path_for", return_value=path),
        TestClient(app) as client,
    ):
        assert client.get(url).json()["decision"]["outcome"] == "REVIEW"
        for y, expected in [(160, "NO_BALL"), (65, "LEGAL")]:
            cal = calibration(y)
            cal.video = job["video_id"]
            cal.reference_frame = 4
            cal.line_revision = str(y)
            cal.source_sha256 = job["source_sha256"]
            cal.save(path)
            params = {"line_revision": cal.line_revision}
            response = client.post(
                url,
                params=params,
                json={
                    "event_id": "bounce-1",
                    "frame": 4,
                    "point": [158, 100],
                    "play_type": "delivery",
                    "verified_verdict": "LEGAL",
                },
            )
            assert response.status_code == 200, response.text
            assert response.json()["decision"]["outcome"] == expected
            assert response.json()["automatic_decision"]["outcome"] == expected
        assert client.get(url, params={"line_revision": "160"}).status_code == 400
        cal.source_sha256 = "f" * 64
        cal.save(path)
        assert client.get(url, params=params).status_code == 400
        assert trace.read_bytes() == snapshot and job["calibration"] is None


def test_three_exposures_required_and_measurement_keeps_provenance():
    tracker = BallCandidateTracker()
    net = Mock(spec=FlightDetector)
    net.recover.return_value = Detection(75, 75, 85, 85, 0.68)
    search = AdaptiveBallSearch(Mock(), "any", flight_net=net)
    search.detect = Mock(return_value=[])
    frame = np.zeros((160, 160, 3), np.uint8)
    for index in (3, 4, 6, 7):
        assert not measure_frame(frame, index, search, tracker)["observations"]
    net.recover.assert_not_called()
    result = measure_frame(frame, 8, search, tracker)
    assert result["observations"][0]["search"] == "flight_yolo"
    assert result["primary_id"] is None
    net.recover.assert_called_once()


def test_heatmap_alone_never_becomes_a_box():
    net = object.__new__(FlightDetector)
    net.long_side = 1536
    net.detect = Mock(return_value=[Detection(76, 76, 84, 84, 0.99)])
    search = AdaptiveBallSearch(Mock(), "any")
    search._crop = Mock(return_value=[])
    frames = [np.zeros((160, 160, 3), np.uint8)] * 3
    assert net.recover(frames, [Detection(75, 75, 85, 85, 0.03)], search) is None
    assert search.stats["flight_checks"] == 1


def test_held_fast_approach_keeps_identity_only_in_the_motion_corridor():
    def advance(dx):
        tracker = BallCandidateTracker(frame_width=800)
        for x, y in [
            (150, 50),
            (155, 65),
            (161, 83),
            (168, 104),
            (168, 104),
            (168 + dx, 170),
        ]:
            result = tracker.update([Detection(x - 6, y - 6, x + 6, y + 6, 0.7)])
        return result[0].track_id

    assert advance(22) == 1
    assert advance(-27) != 1


def test_panning_background_does_not_confirm_a_stationary_object():
    ref = np.random.default_rng(11).integers(0, 255, (320, 480, 3), np.uint8)
    tracker = BallCandidateTracker(frame_width=480)
    search = AdaptiveBallSearch(Mock(), "any")
    with patch("umpire.ball_tracking.rejection_reason", return_value=None):
        for i in range(6):
            frame = np.roll(ref, (i * 9, i * 14), axis=(0, 1))
            x, y = 120 + i * 14, 130 + i * 9
            search.detect = Mock(
                return_value=[Detection(x - 8, y - 8, x + 8, y + 8, 0.9)]
            )
            row = measure_frame(frame, i, search, tracker)
            assert row["primary_id"] is None
        assert row["observations"][0]["background_locked"]


def test_edited_spatial_turn_is_advisory_and_straight_motion_is_ignored():
    from umpire.flight_contact import replay_turn

    def detect(ys):
        points = []
        for i, (x, y) in enumerate(zip([10, 20, 30, 50, 68, 85, 116], ys)):
            r = 5 + i * 0.65
            for _ in range(2):
                points.append(
                    (
                        len(points),
                        {"box": [x - r, y - r, x + r, y + r], "confidence": 0.7},
                    )
                )
        return replay_turn(points, 1, 30)

    assert detect([20, 40, 60, 100, 136, 170, 232]) is None
    turn = detect([20, 38, 60, 116, 141, 166, 213])
    assert turn["review_only"] and turn["frame"] == 6


def test_interrupted_descent_needs_measurements_and_clearance_for_estimate():
    from umpire.clip_decision import _slowdown_estimate

    rows = trajectory([30, 40, 50, 65, 80, 90, 91, 92], [0] * 8)
    event = {
        "frame": 5,
        "point": [160, 90],
        "frame_interval": [4, 5],
        "status": "candidate",
        "score": 0.4,
        "track_id": 1,
        "method": "interrupted-approach",
        "contact_uncertainty_px": 12,
        "detector_anchors": [1, 2, 3, 5, 6],
        "motion_samples": [[4, 158, 75, 10, 10]],
    }
    rows[4]["observations"] = []
    result = _slowdown_estimate(calibration(155), event, rows, 30)
    assert result["outcome"] == "NO_BALL" and result["review_required"]
    assert _slowdown_estimate(calibration(92), event, rows, 30) is None
    assert (
        _slowdown_estimate(calibration(155), dict(event, motion_samples=[]), rows, 30)
        is None
    )
