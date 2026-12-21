"""First contact with a small ball against brighter, similarly coloured turf."""
import json
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from umpire.ball_search import AdaptiveBallSearch
from umpire.ball_tracking import BallCandidateTracker, measure_frame
from umpire.bounce_review import find_bounces
from umpire.clip_decision import decide_clip_bounce
from umpire.detector import Detection
from umpire.fast_rebound import _flattening_turn, _recover
from umpire.midline import MiddleLineCalibration
from umpire.online_bounce import OnlineBounce


def delivery(*, scale=1, sign=1, mode="lime", hits=(6, 7, 8), skip=None, fault=None):
    tracker = BallCandidateTracker(frame_width=480*scale)
    detector = Mock()
    search = AdaptiveBallSearch(detector, mode, enabled=False)
    rows = []
    for i in range(10):
        if i == skip:
            continue
        frame = np.full((320*scale, 480*scale, 3), (80, 225, 195), np.uint8)
        x = (240+sign*12*(i-6))*scale
        y = (180-18*(6-i) if i < 6 or fault == "still falling" else 180-9*(i-6))*scale
        if fault == "horizontal reversal" and i < 6:
            x = 480*scale-x
        if fault == "pan" and i < 6:
            frame[:] = 20 if i % 2 else 200
        if fault == "competing" and i == 5:
            for offset in (-6, 6):
                cv2.circle(frame, (x, y+offset*scale), 4*scale, (45, 175, 160), -1)
        elif (fault != "static" and not (fault == "missing" and i < 6)
              and not (fault == "hidden impact" and i == 6)):
            cv2.circle(frame, (x, y), 4*scale, (45, 175, 160), -1)
        if fault == "ambiguous" and i == 5:
            cv2.circle(frame, (x, y-12*scale), 4*scale, (45, 175, 160), -1)
        d = 5*scale
        confidence = .26 if min(hits) == 6 else .55
        detector.detect.return_value = [Detection(x-d, y-d, x+d, y+d, confidence)] if i in hits else []
        rows.append(measure_frame(frame, 100+i, search, tracker))
    assert detector.detect.call_count == len(rows)
    return json.loads(json.dumps(rows))


def pitch(scale, line):
    def p(x, y):
        return [x*scale, y*scale]
    return MiddleLineCalibration(
        p1=p(50, line), p2=p(430, line), bowler_reference=p(240, 40),
        release_point=p(240, 40), batsman_point=p(240, 290),
        pitch=[p(50, 40), p(430, 40), p(430, 290), p(50, 290)],
        image_size=p(480, 320), band_px=3*scale, verified=True).to_dict()


@pytest.mark.parametrize("scale,sign,mode", [(1, -1, "lime"), (2, 1, "any")])
@pytest.mark.parametrize("line,expected", [(115, "LEGAL"), (185, "REVIEW"), (240, "NO_BALL")])
def test_late_lock_recovers_source_motion_without_inventing_boxes(scale, sign, mode, line, expected):
    rows = delivery(scale=scale, sign=sign, mode=mode)
    cal = pitch(scale, line)
    args = 30, *cal["image_size"]
    event, = find_bounces(rows, *args[:2])
    assert event["method"] == "motion-supported-rebound"
    assert event["frame"] == 106
    assert event["point"] == [240*scale, 185*scale]
    assert all(not r["observations"] for r in rows[:6])
    assert len(event["motion_samples"]) >= 4
    assert decide_clip_bounce(cal, [event], rows, *args)["outcome"] == expected
    assert decide_clip_bounce(None, [event], rows, *args)["outcome"] == "REVIEW"
    online = OnlineBounce(cal, *args)
    preview, = [v for row in rows if (v := online.update(row))]
    assert (preview["frame"], preview["confirmed_frame"], preview["outcome"]) == (106, 108, expected)


@pytest.mark.parametrize("fault", ["missing", "horizontal reversal", "static", "ambiguous", "pan"])
def test_outgoing_detections_alone_cannot_prove_a_bounce(fault):
    rows = delivery(fault=fault)
    assert not find_bounces(rows, 30, 480)
    assert not any(r.get("fast_rebound") for r in rows)


def test_gap_or_lost_follow_through_cannot_support_an_automatic_contact():
    assert not find_bounces(delivery(skip=4), 30, 480)
    assert not find_bounces(delivery(hits=(6, 7)), 30, 480)
    assert not find_bounces(delivery()[:-2], 30, 480)


def test_weak_drift_inside_one_ball_diameter_cannot_start_a_track():
    tracker = BallCandidateTracker(frame_width=1280)
    for x in range(100, 122, 2):
        tracker.update([Detection(x, 100, x+12, 112, .32)])
    assert not tracker.confirmed_ids


def test_missing_detector_boxes_at_impact_need_moving_foreground_between_anchors():
    rows = delivery(hits=(2, 4, 5, 8))
    event, = find_bounces(rows, 30, 480)
    assert event["frame"] == 106 and not event["observed_at_frame"]
    assert [s[0] for s in event["motion_samples"]] == [103, 106, 107]
    assert not rows[6]["observations"] and not rows[7]["observations"]
    assert not find_bounces(delivery(hits=(2, 4, 5, 8), mode="any", fault="static"), 30, 480)


@pytest.mark.parametrize("scale,sign,mode", [(1, 1, "any"), (2, -1, "lime")])
@pytest.mark.parametrize("hits", [(1, 8), (1, 6)])
def test_detector_loss_across_contact_or_at_the_turn(scale, sign, mode, hits):
    rows = delivery(scale=scale, sign=sign, mode=mode, hits=hits)
    assert sum(len(r["observations"]) for r in rows) == 2
    event, = find_bounces(rows, 30, 480*scale)
    assert event["detector_anchors"] == [100+i for i in hits]
    assert event["frame"] == 106
    assert event["point"] == [240*scale, 185*scale]
    assert set(event["evidence_frames"]) == set(range(101,109))
    assert not rows[7]["observations"]
    online = OnlineBounce(pitch(scale, 115), 30, 480*scale, 320*scale)
    call, = [v for row in rows if (v := online.update(row))]
    assert call["confirmed_frame"] == 108
    assert call["outcome"] == "LEGAL"


@pytest.mark.parametrize("fault", ["missing", "horizontal reversal", "static", "competing", "pan",
                                   "still falling", "hidden impact"])
def test_disjoint_hits_must_have_one_consistent_foreground_path(fault):
    assert not find_bounces(delivery(hits=(1, 8), fault=fault), 30, 480)


def test_silent_gap_resets_sparse_recovery():
    assert not find_bounces(delivery(hits=(1, 8), skip=5), 30, 480)


def test_falling_detector_disappearance_is_not_a_contact():
    rows = delivery(hits=(1, 6), fault="still falling")
    assert not any(r.get("fast_rebound") for r in rows)
    assert not find_bounces(rows, 30, 480)


def streak_history(gap, sign=1, scale=1, fault=None):
    pivot = 3+gap
    history = []
    for i in range(pivot+3):
        t = i-pivot
        x = 210+sign*max(0, t)*14
        y = 200+min(0, t)*18-max(0, t)*2
        if fault == "fall" and t > 0:
            y = 200+18*t
        if fault == "reverse" and t == 2:
            x = 210
        x, y = x*scale, y*scale
        w, h = (5*scale, 11*scale) if t < 0 else (10*scale, 8*scale)
        frame = np.full((320*scale, 480*scale, 3), 67, np.uint8)
        colour = (220, 220, 140) if fault == "switch" and t >= 0 else (50, 180, 210)
        if fault != "hidden" or t != -1:
            cv2.ellipse(frame, (x, y), (w-1, h-1), 0, 0, 360, colour, -1)
        if fault == "cut" and t == -1:
            frame[:] = 230
        if fault == "competing" and t == -1:
            cv2.ellipse(frame, (x+12, y), (4, 10), 0, 0, 360, colour, -1)
        observed = i < 3 or t >= 0
        row = dict(frame=200+i, primary_id=5, observations=[
            dict(id=5, confidence=.48, box=[x-w, y-h, x+w, y+h])] if observed else [])
        history.append((frame, row))
    return history


@pytest.mark.parametrize("gap,sign,scale", [(2, 1, 1), (4, -1, 2), (1, -1, 1)])
def test_blurred_descent_to_flat_exit_stays_review_only(gap, sign, scale):
    history = streak_history(gap, sign, scale)
    event = _flattening_turn(history, 5)
    assert event and event["frame"] == 203+gap and event["review_only"]
    assert len(event["motion_samples"]) == gap
    rows = [r for _, r in history]
    rows[-1]["fast_rebound"] = event
    assert all(not r["observations"] for r in rows[3:3+gap])
    saved, = find_bounces(rows, 30, 480*scale)
    cal = pitch(scale, 165)
    online = OnlineBounce(cal, 30, 480*scale, 320*scale)
    preview, = [contact for r in rows if (contact := online.update(r))]
    assert preview["frame"] == saved["frame"] and preview["outcome"] == "REVIEW"
    assert preview["confirmed_frame"] == saved["frame"]+2
    recorded = decide_clip_bounce(cal, [saved], rows, 30, 480*scale, 320*scale)
    assert recorded["outcome"] == "REVIEW"
    assert preview["prediction"] == recorded["prediction"]
    assert preview["prediction"]["outcome"] == "LEGAL"
    assert preview["prediction"]["review_required"]


@pytest.mark.parametrize("fault", ["hidden", "cut", "switch", "competing", "fall", "reverse"])
def test_flat_exit_requires_unambiguous_motion_on_every_frame(fault):
    assert not _flattening_turn(streak_history(2, fault=fault), 5)


def test_one_weak_middle_box_requires_extra_independent_descent():
    images = []
    hits = []
    for i in range(9):
        x, y = 100+12*i, 180-(18 if i < 6 else 9)*abs(i-6)
        frame = np.full((300, 400, 3), 60, np.uint8)
        cv2.circle(frame, (x, y), 4, (90, 180, 210), -1)
        images.append(frame)
        if i >= 6:
            hits.append((i, dict(box=[x-5, y-5, x+5, y+5], confidence=.11 if i == 7 else .35)))
    assert _recover(images, hits, 4)["frame"] == 6
    assert not _recover(images[1:], hits, 4)
    hits[-1][1]["confidence"] = .15
    assert not _recover(images, hits, 4)


def test_brief_washout_requires_both_sides_and_excludes_missing_pixels():
    images, hits = [], []
    for i in range(12):
        x = 70+13*i
        y = 180-3-16*(6-i) if i < 7 else 180-9*(i-7)
        frame = np.full((300, 400, 3), 50, np.uint8)
        if i not in (4, 5):
            cv2.circle(frame, (x, y), 4, (90, 180, 210), -1)
        images.append(frame)
        if i in (7, 10, 11):
            hits.append((i, dict(box=[x-5, y-5, x+5, y+5], confidence=.4)))
    event = _recover(images, hits, 4)
    assert event and event["frame"] == 7 and event["review_only"]
    assert set(event["evidence_frames"]).isdisjoint({4, 5})
    for missing in (1, 2, 3, 6, 8, 9):
        broken = images.copy()
        broken[missing] = images[4]
        assert not _recover(broken, hits, 4)
