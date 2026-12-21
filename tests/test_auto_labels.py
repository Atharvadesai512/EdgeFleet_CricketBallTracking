"""Keep automatically inferred positions out of independent scoring and human labels."""

from types import SimpleNamespace

import numpy as np
import pytest

from data_prep.auto_labels import bounce_labels, check_split, confirm_box, motion_boxes
from data_prep.benchmark_auto_track import match_frame
from data_prep.score_auto_candidate import metrics
from data_prep.train_auto_labels import background_stable, select_boxes
from umpire.detector import Detection


def source(key, group, role):
    return {"key": key, "group": group, "role": role}


def test_reserved_recording_and_renamed_copies_are_never_training_sources():
    test = source("hash", "match", "test")
    check_split([test, source("other", "fresh", "train")], {"hash", "match"})
    for invalid in (source("hash", "new", "train"), source("crop", "match", "val")):
        with pytest.raises(ValueError):
            check_split([invalid], {"hash", "match"})
    with pytest.raises(ValueError):
        check_split([source("one", "same", "train"), source("two", "same", "val")], set())


def test_automatic_boxes_need_primary_motion_from_measured_observations():
    rows = []
    for i in range(7):
        rows.append(
            {
                "frame": i,
                "primary_id": 1,
                "observations": [{"id": 1, "confidence": 0.9, "box": [i * 5 + 2, 65, i * 5 + 10, 73]}],
            }
        )
    assert [b["frame"] for b in motion_boxes(rows, 200, 160)] == list(range(1, 6))
    rows[3].update(observations=[], impact_spot={"id": 1, "spot": [20, 65, 8, 8]})
    assert all(b["frame"] != 3 for b in motion_boxes(rows, 200, 160))
    for r in rows:
        for o in r["observations"]:
            o["box"] = [10, 20, 14, 24]
    assert not motion_boxes(rows, 200, 160)


def test_flip_crop_checks_original_coordinates_and_rejects_competing_boxes():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detected = Detection(300, 60, 310, 70, 0.8)

    def verify(items):
        return confirm_box(frame, [10, 60, 20, 70], SimpleNamespace(detect=lambda *a, **kw: items))

    assert verify([detected]) == ([10, 60, 20, 70], 0.8)
    assert verify([]) is None
    assert verify([detected, detected]) is None


def test_pseudo_label_export_skips_validation_and_spaces_training_samples():
    boxes = [
        {
            "frame": i,
            "box": [0, 0, 10, 10],
            "second_box": [0, 0, 10, 10],
            "iou": 1.0,
            "eligible": True,
            "verified": False,
            "track": 1,
            "confidence": 0.8,
            "second_confidence": 0.85,
        }
        for i in range(11)
    ]
    data = {"role": "train", "balls": boxes, "bounces": []}
    boxes[3]["eligible"] = False
    boxes[4]["second_box"] = [20, 0, 30, 10]
    assert [b["frame"] for b in select_boxes(data)] == [0, 5, 8]
    for role in ("test", "val", "diagnostic"):
        assert select_boxes(dict(data, role=role)) == []


def test_camera_motion_must_not_generate_training_positives():
    image = np.random.default_rng(42).integers(0, 256, (320, 480, 3), dtype=np.uint8)
    assert background_stable(image, image)
    assert not background_stable(image, np.roll(image, 6, axis=1))
    assert not background_stable(None, image)


def test_missing_rebound_evidence_is_not_a_first_bounce_label(monkeypatch):
    event = {
        "frame": 10,
        "point": [50, 80],
        "id": "e",
        "track_id": 1,
        "method": "interrupted-approach",
        "frame_interval": [9, 11],
    }
    monkeypatch.setattr("data_prep.auto_labels.find_bounces", lambda *args: [event])
    response = {"event_id": "e", "status": "unresolved", "reason": "Possible deflection"}
    monkeypatch.setattr("data_prep.auto_labels.decide_clip_bounce", lambda *args: response)
    args = ([], {"verified": True}, 30, 400, 400)
    (label,) = bounce_labels(*args)
    assert label["label"] == "unresolved_turn" and not label["verified"]
    response.update(normalized_pitch_contact=[0.3, 0.5], reason="Touches line")
    (estimate,) = bounce_labels(*args)
    assert estimate["label"] == "first_bounce_estimate" and not estimate["verified"]
    assert estimate["prediction"] is None


def test_detector_metrics_penalize_duplicates_empty_detections_and_missed_balls():
    rows = [
        {"positive": True, "hit": True, "predictions": 2, "error_px": 2, "iou": 0.6},
        {"positive": True, "hit": False, "predictions": 0, "error_px": None, "iou": 0},
        {"positive": False, "hit": False, "predictions": 1, "error_px": None, "iou": 0},
    ]
    values = metrics(rows)
    assert (values["tp"], values["fp"], values["fn"]) == (1, 2, 1)
    assert (values["precision"], values["recall"], values["f1"]) == (0.33333, 0.5, 0.4)


def test_recorded_primary_score_ignores_other_candidates_and_interpolated_gaps():
    ball = np.array([20, 50, 28, 58])
    row = {
        "frame": 28,
        "primary_id": 5,
        "primary_path_id": -2,
        "observations": [
            {"id": 5, "box": [55, 50, 62, 57]},
            {"id": 8, "path_id": -2, "box": ball.tolist()},
        ],
    }
    result = match_frame(row, ball)
    assert result["hit"] and result["iou"] == 1 and result["predictions"] == 1
    assert not match_frame(row, None)["hit"]
    row["observations"].pop()
    row["impact_spot"] = {"spot": ball.tolist()}
    result = match_frame(row, ball)
    assert not result["hit"] and result["predictions"] == 0
