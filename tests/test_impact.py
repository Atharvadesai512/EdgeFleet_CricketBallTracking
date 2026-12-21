"""Small moving balls, missing detector boxes and first-contact decisions."""

import json
from collections import deque

import cv2
import numpy as np
import pytest

from tests.test_fast_rebound import delivery, pitch
from umpire.bounce_review import find_bounces
from umpire.clip_decision import decide_clip_bounce, separate_delivery_calls
from umpire.impact import impact_turn, support_descent
from umpire.online_bounce import OnlineBounce


def sequence(scale=1, sign=1, colour=235, fault=None, offset=0, identity=1):
    history = deque(maxlen=12)
    rows = []
    for i in range(11):
        image = np.full((320 * scale, 480 * scale, 3), 110, np.uint8)
        direction = -sign if fault == "reverse" and i > 7 else sign
        x = (240 + direction * 10 * (i - 7)) * scale
        slope = 14 if i <= 7 or fault == "falling" else -7
        y = (180 + slope * (i - 7)) * scale
        d = 5 * scale
        if fault == "cut" and i >= 5:
            image[:] = 30
        if fault == "competing" and i == 5:
            for delta in (-6, 6):
                cv2.circle(image, (x, y + delta * scale), 4 * scale, (colour,) * 3, -1)
        elif fault != "static" and not (fault == "hidden" and i == 7):
            cv2.circle(image, (x, y), 4 * scale, (colour,) * 3, -1)
        hit = i <= 4 or (i >= 9 and fault != "no exit")
        box = {"id": identity, "box": [x - d, y - d, x + d, y + d], "confidence": 0.65}
        row = {"frame": i + offset, "primary_id": identity, "observations": [box] if hit else []}
        history.append((image, row))
        rows.append(row)
        support_descent(history)
        if event := impact_turn(rows):
            row["fast_rebound"] = event
    return json.loads(json.dumps(rows))


@pytest.mark.parametrize("scale,sign,colour", [(1, -1, 235), (2, 1, 25)])
@pytest.mark.parametrize("line,expected", [(115, "LEGAL"), (240, "NO_BALL"), (185, None)])
def test_gap_decision_live_and_recorded(scale, sign, colour, line, expected):
    rows = sequence(scale, sign, colour)
    cal = pitch(scale, line)
    args = (30, *cal["image_size"])
    assert all(not row["observations"] and "impact_spot" in row for row in rows[5:9])
    (event,) = find_bounces(rows, *args[:2])
    assert event["gap_fit"] and event["frame"] == 7
    assert event["point"] == [240 * scale, 185 * scale]
    assert event["detector_anchors"] == [2, 3, 4, 9]
    offline = decide_clip_bounce(cal, [event], rows, *args)
    online = OnlineBounce(cal, *args)
    (live,) = [v for row in rows if (v := online.update(row))]
    assert live["frame"] == event["frame"]
    assert live["confirmed_frame"] == 9
    for result in (offline, live):
        assert result["outcome"] == "REVIEW"
        assert (result.get("prediction") or {}).get("outcome") == expected
        if expected:
            assert result["prediction"]["review_required"]
    assert not decide_clip_bounce(None, [event], rows, *args).get("prediction")


@pytest.mark.parametrize("fault", ["cut", "no exit", "static", "reverse", "falling"])
def test_gap_cannot_create_contact_by_itself(fault):
    rows = sequence(fault=fault)
    assert not any(row.get("fast_rebound") for row in rows)
    if fault in ("static", "cut"):
        assert not any(row.get("impact_spot") for row in rows)


def test_tracker_drops_local_motion_history_on_skipped_camera_exposure():
    hits = (0, 1, 2, 3, 4, 9)
    continuous = delivery(hits=hits, mode="any")
    interrupted = delivery(hits=hits, mode="any", skip=6)
    assert [r["frame"] for r in continuous if "impact_spot" in r] == [105, 106, 107, 108]
    assert [r["frame"] for r in interrupted if "impact_spot" in r] == [105]
    assert not any(r.get("fast_rebound") for r in interrupted)


@pytest.mark.parametrize("sign,scale", [(-1,1),(1,2)])
def test_short_slowdown_across_a_measured_streak_is_only_a_review_hint(sign, scale):
    rows = []
    for i,y in enumerate([80,95,110,125,132,133]):
        x,y = (230+sign*5*i)*scale, y*scale
        radius = 5*scale
        box = [x-radius,y-radius,x+radius,y+radius]
        row = dict(frame=40+i, primary_id=1, observations=[dict(id=1,box=box,confidence=.6)])
        if i == 3:
            row.update(observations=[], impact_spot=dict(id=1,spot=[x,y,8*scale,15*scale]))
        rows.append(row)
    hint = impact_turn(rows)
    assert hint["review_only"] and hint["frame_interval"] == [43,44]
    rows[-1]["slowdown_hint"] = hint
    events = find_bounces(rows,30,480*scale)
    assert len(events) == 1 and events[0]["frame"] == 44
    cal = pitch(scale,200)
    call = decide_clip_bounce(cal,events,rows,30,*cal["image_size"])
    assert call["outcome"] == "REVIEW" and not call.get("prediction")
    live = OnlineBounce(None,30,*cal["image_size"])
    contacts = [c for row in rows if (c := live.update(row))]
    assert len(contacts) == 1 and contacts[0]["frame"] == 44
    assert not live.reported
    assert not rows[3]["observations"]
    for fault in ("missing","turn","continues","skip"):
        bad = json.loads(json.dumps(rows))
        if fault=="missing":
            bad[3].pop("impact_spot")
        elif fault=="turn":
            bad[-1]["observations"][0]["box"] = rows[2]["observations"][0]["box"]
        elif fault=="continues":
            bad[-1]["observations"][0]["box"][3] += 20*scale
        else:
            bad[-1]["frame"] += 1
        assert impact_turn(bad) is None


def test_ambiguous_pixels_cannot_count_as_a_measurement():
    rows = sequence(fault="competing")
    assert "impact_spot" not in rows[5]
    assert all(5 not in row["fast_rebound"]["evidence_frames"] for row in rows if "fast_rebound" in row)


def test_hidden_impact_uses_an_interval_and_never_inserts_a_detection():
    rows = sequence(fault="hidden")
    assert not rows[7]["observations"] and "impact_spot" not in rows[7]
    (event,) = find_bounces(rows, 30, 480)
    assert not event["observed_at_frame"]
    assert event["frame"] == 7 and event["frame_interval"] == [6, 8]
    assert 7 not in event["evidence_frames"]
    assert event["review_only"]


def test_second_turn_cannot_steal_first_call_or_block_another_delivery():
    first = sequence()
    second = sequence(identity=2, offset=80)
    rows = first + second
    start, other = find_bounces(rows, 30, 480)
    later = dict(start, frame=11, id="later", gap_fit=False)
    args = pitch(1, 115), [start, later, other], rows, 30, 480, 320
    calls = separate_delivery_calls(*args)
    assert [d["source_frame"] for d in calls.values()] == [7, 87]
    assert not decide_clip_bounce(*args, selected_event_id="later").get("prediction")
    assert not decide_clip_bounce(*args, selected_event_id=start["id"], play_type_override="fielding").get(
        "prediction"
    )
    assert decide_clip_bounce(args[0], [start, later], first, *args[3:])["source_frame"] == 7


def test_ball_return_and_repeat_hops_cannot_borrow_the_original_release():
    cal = pitch(1, 115)

    def prediction(heights):
        rows = [
            {
                "frame": i,
                "primary_id": 1,
                "observations": [{"id": 1, "box": [230, y - 5, 240, y + 5], "confidence": 0.75}],
            }
            for i, y in enumerate(heights)
        ]
        event = {
            "id": "test",
            "frame": len(rows) - 1,
            "track_id": 1,
            "status": "candidate",
            "point": [235, heights[-1] + 5],
            "review_only": True,
            "method": "motion-supported-rebound",
            "note": "Contact estimate",
        }
        return decide_clip_bounce(cal, [event], rows, 30, 480, 320).get("prediction")

    # Same release and contact, with and without an intervening shot.
    assert prediction([20, 42, 68, 84, 101, 125, 144, 161, 180])["outcome"] == "LEGAL"
    assert not prediction([20, 50, 80, 120, 155, 110, 80, 70, 64, 86, 119, 140, 180])
    assert not prediction([12, 16, 21, 24, 28, 31, 38, 46, 55, 39, 21, 15, 19, 44, 80, 105])
    # The earlier turn can be well past the release plane in perspective.
    assert not prediction([12, 20, 33, 44, 56, 65, 72, 80, 90, 65, 54, 51, 52, 80, 100, 106])
    assert prediction([10, 21, 32, 43, 54, 65, 76, 87, 98])["outcome"] == "NO_BALL"


def test_single_delivery_with_unrelated_return_and_no_selected_frame():
    rows = sequence() + sequence(identity=2, offset=90)
    first, returned = find_bounces(rows, 30, 480)
    for row in rows[11:]:
        for item in row["observations"]:
            item["box"][1] += 110
            item["box"][3] += 110
    returned["motion_samples"] = []
    calls = separate_delivery_calls(pitch(1, 115), [first, returned], rows, 30, 480, 320)
    assert list(calls) == [first["id"]]
    assert calls[first["id"]]["prediction"]["outcome"] == "LEGAL"
