from collections import Counter
from threading import Lock
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import torch
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes

from data_prep.learning_validation import gate, score_primary_track
from data_prep.train_temporal_detector import fit, recordings
from umpire.ball_appearance import visible_lower_edge
from umpire.ball_search import AdaptiveBallSearch
from umpire.ball_tracking import BallCandidateTracker, measure_frame
from umpire.bounce_review import _refine_contact, find_bounces
from umpire.detector import Detection, YoloDetector
from umpire.gpu_replay import single_class_boxes
from umpire.temporal_detector import TemporalDetector, load_model, model_for


def test_seed_and_split_are_verified_before_training_or_use(tmp_path):
    weights = tmp_path/"different.pt"
    weights.write_bytes(b"other checkpoint")
    assert model_for(weights) is None
    with pytest.raises(ValueError, match="Overlapping"):
        recordings(tmp_path, tmp_path/"missing.csv", dict(
            local_recordings=dict(train=["a"], val=["b"], test=["a"]), training_source_keys=["a"]))
    with pytest.raises(ValueError, match="both positive"):
        fit([([0]*7, 1)]*3)
    model = fit([([1]*7, 1), ([0]*7, 0)]*5)
    assert model["intercept"] < 0 < model["intercept"]+sum(model["coefficients"])


def exposure(x, y=70, color=(210, 215, 230)):
    frame = np.full((180, 320, 3), 85, np.uint8)
    cv2.circle(frame, (x, y), 4, color, -1)
    return frame, Detection(x-5, y-5, x+5, y+5, .04)


@pytest.mark.parametrize("color", [(210, 215, 230), (30, 210, 215), (30, 35, 230)])
def test_temporal_path_needs_real_motion_and_never_creates_a_ruling(color):
    detector = Mock(spec=YoloDetector)
    detector.temporal_model = load_model()
    search = AdaptiveBallSearch(detector, "any")
    tracker = BallCandidateTracker(frame_width=320)
    rows = []
    for i in range(10):
        frame, box = exposure(40+12*i, 100-7*abs(i-5), color)
        detector.detect_with_proposals.return_value = ([], [box])
        rows.append(measure_frame(frame, i, search, tracker))
    assert detector.detect_with_proposals.call_count == len(rows)
    detector.detect.assert_not_called()
    assert all(r["primary_id"] is None for r in rows[:4])
    assert rows[4]["primary_id"] < 0 and rows[4]["observations"][0]["confidence"] == .04
    assert rows[6]["primary_id"] is None  # a reversal breaks this straight path
    assert not tracker.confirmed_ids and not find_bounces(rows, 30, 320)
    assert all(not r["detections"] for r in rows)


def test_model_rejects_stationary_lights_simultaneous_tracks_and_frame_breaks():
    temporal = TemporalDetector(load_model())
    frame, box = exposure(60)
    assert not temporal.update(2, frame, frame, frame, [box])
    blank = np.full_like(frame, 85)
    second, box2 = exposure(145)
    assert not temporal.update(3, cv2.max(frame, second), blank, blank, [box, box2])
    assert not TemporalDetector(load_model(), "lime").update(4, frame, blank, blank, [box])
    for index in range(5, 8):
        img, candidate = exposure(20+index*12)
        assert temporal.update(index, img, blank, blank, [candidate])
    assert temporal.confirmed
    assert not temporal.update(10, frame, None, None, [box])
    assert not temporal.confirmed and not temporal.samples


def test_lower_threshold_keeps_original_outputs_separate_in_one_call():
    net = YoloDetector.__new__(YoloDetector)
    net._lock, net.conf = Lock(), .1
    net._detect = Mock(return_value=[Detection(1, 2, 6, 8, c) for c in [.31, .12]+[.04]*22])
    frame = object()
    boxes, proposals = net.detect_with_proposals(frame)
    net._detect.assert_called_once_with(frame, None, .006)
    assert [d.conf for d in boxes] == [.31, .12]
    assert len(proposals) == 16 and proposals[-1].conf == .04


@pytest.mark.parametrize("shape,source", [((960, 544), (1280, 720, 3)), ((416, 416), (224, 224, 3))])
def test_single_class_postprocessing_matches_ultralytics(shape, source):
    x = torch.rand((1, 5, 256), generator=torch.Generator().manual_seed(10))
    x[0, :2] *= 350
    x[0, 2:4] *= 120
    x[0, :4, 0:3] = x[0, :4, 4:5]
    original = x.clone()
    expected = non_max_suppression(x.clone(), .10, .50, [0])[0]
    scale_boxes(shape, expected[:, :4], source)
    actual = single_class_boxes(x, .10, shape, source)
    np.testing.assert_allclose(actual, expected[:, :5].numpy(), atol=.0001)
    assert torch.equal(original, x)
    assert single_class_boxes(x, 1, shape, source) == []
    assert single_class_boxes(torch.ones((1, 5, 513)), .1, shape, source) is None


@pytest.mark.parametrize("direction,sharp", [(1, 1), (-1, 2), (1, None)])
def test_equal_heights_require_opposite_blur_and_independent_sharpness(direction, sharp):
    observations = {}
    for i in range(4):
        x = 120+direction*25*i
        frame = np.full((150, 320, 3), 70, np.uint8)
        broad = i != sharp
        cv2.ellipse(frame, (x, 80), (14, 5) if broad else (8, 4),
                    direction*(28 if i <= 1 else -28), 0, 360, (160,)*3 if broad else (230,)*3, -1)
        box = [x-17, 68, x+17, 92]
        evidence = {}
        assert visible_lower_edge(frame, box, evidence=evidence) is not None
        observations[i] = dict(box=box, confidence=.8, edge_evidence=evidence,
                               visible_edge=[x, 88 if i in (1, 2) else 82])
    event = dict(method="measured-descent-rebound", point=[120+37.5*direction, 90],
                 frame=2, frame_interval=[1, 2], contact_frame_float=1.5, contact_uncertainty_px=20)
    _refine_contact(event, observations)
    if sharp is None:
        assert "edge_tiebreak" not in event
        assert event["point"] == [120+37.5*direction, 88]
    else:
        assert event["frame"] == sharp and event["edge_tiebreak"] == "opposite-streaks"
        assert event["contact_uncertainty_px"] >= 25
        assert event["frame_interval"] == [1, 2]


def test_model_gate_catches_lost_or_wrong_primary_despite_raw_detector_gain():
    labels = [dict(kind="ball", box=[10, 10, 20, 20], frame=0),
              dict(kind="no_ball", frame=1), dict(kind="ball", frame=2, weak=True)]
    observations = [dict(id=-2, box=[10, 10, 20, 20]), dict(id=3, box=[70, 80, 90, 100])]
    def measure(identity):
        costs = Counter()
        score_primary_track(costs, labels, [
            dict(frame=0, primary_id=identity, observations=observations),
            dict(frame=1, primary_id=None, observations=observations),
            dict(frame=2, primary_id=None, observations=[])])
        return costs
    assert not any(measure(-2).values())
    for missed in (None, 3):
        assert gate(dict(measure(-2), ball_misses=2), dict(measure(missed), ball_misses=1))
