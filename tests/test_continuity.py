"""Source-supported recovery must not alter detector observations or train on them."""

import json
from copy import deepcopy
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from data_prep import continuous_learning as learner
from umpire.bounce_review import find_bounces
from umpire.continuity import follow_gap, recover_turn
from umpire.learning import missed_frames
from umpire.online_bounce import OnlineBounce


def sequence(*, dx=5, gap=4, weak=False, hidden=False, cut=False, reverse=False):
    history = []
    pivot = 4 + gap
    for i in range(pivot + 3):
        x = 100 + dx * (i if not reverse or i <= pivot else 2 * pivot - i)
        y = 40 + 12 * min(i, pivot) - 7 * max(0, i - pivot)
        image = np.full((240, 320, 3), 100 if cut and i >= 6 else 30, np.uint8)
        missing = 4 <= i < pivot
        if not missing or not hidden:
            cv2.circle(image, (x, y), 4, (65, 195, 180), -1)
        identity = -2 if weak and i == 2 else 1
        item = {
            "id": identity,
            "box": [x - 5, y - 5, x + 5, y + 5],
            "confidence": 0.08 if identity < 0 else 0.7,
        }
        row = {"frame": i, "primary_id": identity, "observations": [] if missing else [item]}
        history.append((image, row))
    return history


@pytest.mark.parametrize("dx, weak", [(5, True), (-5, False), (0, False)])
def test_motion_support_across_gap_is_causal_and_review_only(dx, weak):
    history = sequence(dx=dx, weak=weak)
    rows = [row for _, row in history]
    before = deepcopy(rows)
    for n in range(1, len(rows) + 1):
        follow_gap(history[:n])
        if n < len(rows):
            assert recover_turn(history[:n]) is None
    event = recover_turn(history)
    assert event and event["frame"] == 8 and event["review_only"]
    assert [p[0] for p in event["motion_samples"]] == [4, 5, 6, 7]
    assert [r["frame"] for r in rows if "bridge_spot" in r] == [4, 5]
    assert all(r["observations"] == old["observations"] for r, old in zip(rows, before))
    rows[-1]["bridge_turn"] = event
    events = find_bounces(rows, 30, 320)
    assert len(events) == 1 and events[0]["frame"] == 8 and events[0]["review_only"]
    online = OnlineBounce(None, 30, 320, 240)
    calls = [e for row in rows if (e := online.update(row))]
    assert len(calls) == 1 and calls[0]["outcome"] == "REVIEW"
    assert calls[0]["confirmed_frame"] == 10
    assert not online.reported


@pytest.mark.parametrize("changes", [{"hidden": True}, {"cut": True}, {"gap": 5}, {"reverse": True}])
def test_no_interpolation_through_occlusion_cut_long_loss_or_deflection(changes):
    assert recover_turn(sequence(**changes)) is None


def test_competing_track_cannot_supply_the_descent():
    history = sequence()
    other = history[2][1]
    other["primary_id"] = other["observations"][0]["id"] = 7
    assert recover_turn(history) is None


def test_short_rebound_requires_five_local_pixel_measurements():
    history = sequence(gap=0, dx=10)
    history[-1][1]["observations"].clear()
    event = recover_turn(history)
    assert event and event["short_exit"] and event["review_only"] and event["frame"] == 4
    history[3][0][:] = 30
    assert recover_turn(history) is None


def test_a_growing_box_without_descent_cannot_start_a_bounce():
    rows = []
    for i, (y, radius) in enumerate([(48, 3), (48, 5), (46, 5), (44, 5), (42, 5)]):
        x = 100 + i * 3
        item = {"id": 1, "box": [x - 3, y - radius, x + 3, y + radius], "confidence": 0.6}
        rows.append({"frame": i, "primary_id": 1, "observations": [item]})
    assert find_bounces(rows, 30, 640) == []


def test_review_queue_prefers_an_unlabeled_source_frame_before_contact(tmp_path):
    history = sequence()
    history[-1][1]["bridge_turn"] = recover_turn(history)
    trace = tmp_path / "trace.jsonl"
    trace.write_text("".join(json.dumps(row) + "\n" for _, row in history), encoding="utf-8")
    assert missed_frames(trace, 30) == [{"frame": 7, "time_s": 7 / 30, "reason": "Before possible bounce"}]
    assert missed_frames(trace, 30, verified={7})[0]["frame"] == 6
    assert not missed_frames(trace, 30, verified={4, 5, 6, 7})


def test_weak_predictions_cannot_trigger_or_enter_yolo_training(tmp_path):
    guess = {"frame": 1, "kind": "ball", "box": [1, 2, 4, 5], "weak": True}
    explicit = {"frame": 2, "kind": "no_ball", "box": None, "weak": False}
    source = {"role": "train", "key": "source", "labels": [guess, {"frame": 3, "kind": "ball"}]}
    assert learner.detector_digest([source]) is None
    assert not learner.verified_labels(source)
    assert not learner.verified_labels(dict(source, role="test", labels=[explicit]))
    with patch.object(learner, "source_key", return_value="seed"):
        clean = learner.detector_digest([dict(source, labels=[explicit])])
        assert clean and clean == learner.detector_digest([dict(source, labels=[guess, explicit])])
    with patch.object(learner.shutil, "copytree"), patch.object(learner, "resolve_video") as resolve:
        (tmp_path / "data").mkdir()
        learner.training_set(None, tmp_path, [source])
        resolve.assert_not_called()
