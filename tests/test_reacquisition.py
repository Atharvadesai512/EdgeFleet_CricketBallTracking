"""Synthetic deliveries exercise the causal and saved paths without a trained model."""
from copy import deepcopy
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from umpire.ball_appearance import preceding_streak, tiny_turn_patch, tiny_turn_point
from umpire.ball_search import AdaptiveBallSearch
from umpire.ball_tracking import BallCandidateTracker, measure_frame
from umpire.bounce_review import find_bounces
from umpire.clip_decision import decide_clip_bounce, separate_delivery_calls
from umpire.detector import Detection
from umpire.midline import MiddleLineCalibration
from umpire.online_bounce import OnlineBounce


def pitch(line, scale):
    def p(x, y):
        return [x*scale, y*scale]
    return MiddleLineCalibration(
        p1=p(30, line), p2=p(290, line), bowler_reference=p(160, 20),
        release_point=p(160, 20), batsman_point=p(160, 220),
        pitch=[p(30, 20), p(290, 20), p(290, 220), p(30, 220)],
        image_size=p(320, 240), band_px=4*scale, verified=True).to_dict()


def delivery(scale=1, sign=1, colour=(220, 230, 225), gap=7, skip=False):
    tracker = BallCandidateTracker(frame_width=320*scale)
    detector = Mock()
    search = AdaptiveBallSearch(detector, "any", enabled=False)
    rows = []
    impact = 6+gap
    for i in range(impact+4):
        frame = np.full((240*scale, 320*scale, 3), (65, 120, 95), np.uint8)
        x = (160+sign*(i-6)*3)*scale
        y = (25+8*i if i <= 6 else 148-6*(i-impact))*scale
        boxes = []
        if i <= 6 or i >= impact:
            r = 5*scale
            cv2.circle(frame, (x, y), r, colour, -1)
            boxes.append(Detection(x-r, y-r, x+r, y+r, .7))
        elif i == impact-1:
            if skip:
                continue
            cv2.line(frame, (x-2*sign*scale, 131*scale), (x+2*sign*scale, 143*scale),
                     colour, 5*scale)
        detector.detect.return_value = boxes
        rows.append(measure_frame(frame, i, search, tracker))
    return rows


@pytest.mark.parametrize("scale,sign,colour", [(1, 1, (210, 225, 211)), (2, -1, (22, 40, 233))])
@pytest.mark.parametrize("line,expected", [(90, "LEGAL"), (155, "REVIEW"), (200, "NO_BALL")])
def test_turn_with_a_gap_uses_the_same_source_evidence_live_and_recorded(scale, sign, colour, line, expected):
    rows = delivery(scale, sign, colour)
    cal = pitch(line, scale)
    args = (30, *cal["image_size"])
    event, = find_bounces(rows, *args[:2])
    assert event["method"] == "reacquired-rebound"
    assert event["frame_interval"] == [12, 13]
    assert event["point"] == [(160+sign*21)*scale, 153*scale]
    assert all(not r["observations"] for r in rows[7:13])
    assert decide_clip_bounce(cal, [event], rows, *args)["outcome"] == expected
    online = OnlineBounce(cal, *args)
    contact, = [e for row in rows if (e := online.update(row))]
    assert contact["outcome"] == expected
    assert contact["frame"] == event["frame"]
    assert contact["source_delay_ms"] == 100


def test_interrupted_flight_rejects_missing_ambiguous_or_reversing_evidence():
    rows = delivery()
    assert not find_bounces(rows[:-1], 30, 320)
    assert not find_bounces(rows[7:], 30, 320)
    assert not find_bounces(delivery(skip=True), 30, 320)
    assert not find_bounces(delivery(gap=15), 30, 320)
    ambiguous = deepcopy(rows)
    for row in ambiguous[:7]:
        row["observations"].append(dict(row["observations"][0], id=30))
    ambiguous[4]["primary_id"] = 30
    assert not find_bounces(ambiguous, 30, 320)
    for i, row in enumerate(rows[-4:]):
        item = row["observations"][0]
        item["box"] = [v - i*9 if index%2 == 0 else v for index, v in enumerate(item["box"])]
    assert not find_bounces(rows, 30, 320)


def test_weak_approach_needs_independent_streak_and_rising_boxes_and_stays_review_only():
    rows = delivery()
    for row in rows[:7]:
        row["primary_id"] = -1
        row["observations"][0].update(id=-1, confidence=.04, motion_score=.9, search="temporal_yolo")
    event, = find_bounces(rows, 30, 320)
    assert event["temporal_approach"] and event["frame"] == 13
    assert decide_clip_bounce(pitch(90, 1), [event], rows, 30, 320, 240)["outcome"] == "REVIEW"
    online = OnlineBounce(pitch(90, 1), 30, 320, 240)
    preview, = [e for row in rows if (e := online.update(row))]
    assert preview["frame"] == 13 and preview["outcome"] == "REVIEW"
    rows[13]["observations"][0].pop("streak")
    assert not find_bounces(rows, 30, 320)


def test_long_gap_and_incomplete_pitch_cannot_clear_a_decision():
    rows = delivery(gap=11)
    event, = find_bounces(rows, 30, 320)
    for cal in (None, pitch(90, 1)):
        assert decide_clip_bounce(cal, [event], rows, 30, 320, 240)["outcome"] == "REVIEW"


def test_reacquisition_does_not_overwrite_a_previous_call_or_merge_independent_plays():
    rows = delivery()
    cal = pitch(90, 1)
    online = OnlineBounce(cal, 30, 320, 240)
    online.reported.add(1)
    assert not any(online.update(row) for row in rows)
    assert 2 in online.reported
    second = delivery(sign=-1)
    for row in second:
        row["frame"] += 45
        if row["primary_id"] is not None:
            row["primary_id"] += 2
        for item in row["observations"]:
            item["id"] += 2
    rows.extend(second)
    events = find_bounces(rows, 30, 320)
    assert len(events) == 2
    calls = separate_delivery_calls(cal, events, rows, 30, 320, 240)
    assert [d["outcome"] for d in calls.values()] == ["LEGAL", "LEGAL"]
    events[1]["approach_id"] = events[0]["track_id"]
    assert not separate_delivery_calls(cal, events, rows, 30, 320, 240)


def test_static_stripe_scene_change_and_duplicate_frame_are_not_an_incoming_ball():
    frame = np.zeros((100, 100, 3), np.uint8)
    cv2.line(frame, (50, 25), (50, 37), (255, 255, 255), 5)
    old = frame.copy()
    cv2.circle(frame, (50, 45), 5, (255, 255, 255), -1)
    for previous in (old, frame, 255-frame, frame[:30]):
        assert preceding_streak(previous, frame, (45, 40, 55, 50)) is None


def test_tiny_turn_is_always_review_only_and_never_adds_detector_boxes():
    def image(x, y):
        frame = np.full((240, 320, 3), 65, np.uint8)
        cv2.circle(frame, (x, y), 2, (200, 220, 200), -1)
        return frame
    previous, pivot, following = image(158, 130), image(160, 138), image(161, 134)
    patch = tiny_turn_patch(previous, Detection(155, 133, 165, 143, .3))
    assert tiny_turn_point(patch, pivot, pivot) is None
    assert tiny_turn_point(patch, pivot, image(161, 143)) is None
    rows = []
    tracker = BallCandidateTracker(frame_width=320)
    detector = Mock()
    search = AdaptiveBallSearch(detector, "any", enabled=False)
    for i in range(13):
        x, y = 138+2*i, 28+10*i
        frame = {10: previous, 11: pivot, 12: following}.get(i, image(x, y))
        detector.detect.return_value = [Detection(x-5, y-5, x+5, y+5, .75)] if i < 9 or i == 11 else []
        rows.append(measure_frame(frame, i, search, tracker))
    assert rows[-1]["observations"] == []
    event, = find_bounces(rows, 30, 320)
    assert event["method"] == "tiny-rebound"
    assert event["frame"] == 11
    cal = pitch(80, 1)
    assert decide_clip_bounce(cal, [event], rows, 30, 320, 240)["outcome"] == "REVIEW"
    online = OnlineBounce(cal, 30, 320, 240)
    contact, = [e for row in rows if (e := online.update(row))]
    assert contact["outcome"] == "REVIEW"
    assert not online.reported


def test_stationary_lights_do_not_consume_crops_and_mirrored_boxes_are_unflipped():
    frame = np.zeros((300, 400, 3), np.uint8)
    tracker = BallCandidateTracker(frame_width=400)
    for _ in range(6):
        tracker.update([Detection(30, 40, 40, 50, .55)])
    detector = Mock()
    detector.detect.return_value = []
    search = AdaptiveBallSearch(detector, "any")
    search.detect(frame, tracker)
    assert search.stats["crop_calls"] == 0
    detector.detect.return_value = [Detection(20, 40, 30, 50, .6)]
    hit, = search._crop(frame, [200, 150], 100, mirror=True)
    assert hit.box == (220, 140, 230, 150)
