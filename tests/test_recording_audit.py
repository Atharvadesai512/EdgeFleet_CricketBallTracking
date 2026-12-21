import json

import pytest

from data_prep import audit_recordings as audit
from data_prep import audit_live
from data_prep import train_cross_session as candidate


def test_live_replay_only_uses_source_and_camera_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    video = tmp_path/"sessions/videos/source.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"session")
    cal = dict(verified=True, image_size=[1280, 720])
    job = dict(video_id="upload:source.mp4", source_sha256=audit.source_key(video),
               calibration=cal, color_mode="lime", small_ball_search=True,
               start_s=12., end_s=13., bounce_events=[dict(frame=543, point=[10, 15])])
    assert audit_live.camera_inputs(job) == (video, cal, "lime", True)
    job["bounce_events"].clear()
    assert audit_live.camera_inputs(job) == (video, cal, "lime", True)
    with pytest.raises(ValueError, match="pitch"):
        audit_live.camera_inputs(dict(job, calibration=dict(verified=False)))
    video.write_bytes(b"changed session")
    with pytest.raises(ValueError, match="unchanged"):
        audit_live.camera_inputs(job)


def test_only_primary_detector_boxes_count_toward_tracking_recall(tmp_path):
    trace = tmp_path/"trace.jsonl"
    box = [10, 20, 16, 26]
    labels = [dict(frame=f, box=box if f < 3 else None, weak=f == 4) for f in range(5)]
    rows = [dict(frame=f, primary_id=1, observations=[dict(id=1 if f != 1 else 2, box=box)])
            for f in range(5)]
    rows[2].update(observations=[], flight=dict(spot=[13, 23, 6, 6]))
    trace.write_text("\n".join(json.dumps(row) for row in rows))
    result = audit.track_coverage(labels, trace)
    assert result == dict(labeled_ball_frames=3, empty_frames=1, predictions=2, hits=1,
                          precision=.5, recall=1/3)


def test_replay_is_blind_to_review_locations(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path/"sessions/videos/blind.mp4"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"independent source")
    source = dict(role="val", video_id="upload:blind.mp4", key=audit.source_key(path),
                  clips=[dict(contacts=[dict(frame=15, rejected=False)])])
    class Reader:
        def get(self, key):
            return 30

        def release(self):
            pass

    monkeypatch.setattr(audit.cv2, "VideoCapture", lambda path: Reader())
    monkeypatch.setattr(audit, "source_frame_count", lambda path: 180)
    body = audit.submission(source, "any")
    assert body == dict(video_id="upload:blind.mp4", start_s=0, end_s=6, color_mode="any",
                        model="adaptive", trajectory_mode="smooth", small_ball_search=True)
    source["clips"][0]["contacts"][0]["frame"] = 158
    assert audit.submission(source, "any") == body
    with pytest.raises(ValueError):
        audit.submission(dict(source, role="train"), "any")
    path.write_bytes(b"different footage under the same name")
    with pytest.raises(ValueError):
        audit.submission(source, "any")


def test_audit_counts_only_reference_contacts_and_fails_on_partial_runs():
    source = dict(role="val", video_id="upload:test.mp4", key="abc", clips=[
        dict(contacts=[dict(frame=i, rejected=False) for i in (15, 17, 98)]),
        dict(contacts=[dict(frame=98, rejected=True), dict(frame=44, rejected=True)])])
    job = dict(video_id=source["video_id"], source_sha256=source["key"], status="finished",
               id="run", checkpoint_sha256="checkpoint", tracker_version="tracker",
               processed_frames=120, total_frames=120, start_s=0, tracking_fps=30,
               missing_tail_frames=0, detector_calls=123, tracked_frames=65, visual_frames=7,
               bounce_events=[dict(frame=i) for i in (16, 44, 55)])
    review = dict(delivery_outcomes={}, missing_rebounds=[])
    result = audit.compare(source, job, review)
    assert result["confirmed_matches"] == {15: 16, 17: None}
    assert result["repeated_rejections"] == {44: 44}
    assert result["conflicting_labels"] == [98]
    with pytest.raises(ValueError):
        audit.compare(source, dict(job, processed_frames=109), review)


def test_candidate_rejects_renamed_holdout_and_inherited_training_footage(tmp_path, monkeypatch):
    weights = tmp_path/"base.pt"
    weights.write_bytes(b"model")
    validation = tmp_path/"recording.mp4"
    validation.write_bytes(b"validation")
    duplicate = tmp_path/"renamed.mp4"
    duplicate.write_bytes(validation.read_bytes())
    seed = dict(checkpoint_sha256=candidate.digest(weights), training_source_keys=[], training_groups=[])
    metadata = weights.with_suffix(".training.json")
    metadata.write_text(json.dumps(seed))
    monkeypatch.setattr(candidate, "BASE", weights)
    with pytest.raises(ValueError, match="disjoint"):
        candidate.prepare(tmp_path, tmp_path/"run", validation, [duplicate])
    metadata.write_text(json.dumps(dict(seed, training_source_keys=[candidate.digest(validation)])))
    with pytest.raises(ValueError, match="disjoint"):
        candidate.prepare(tmp_path, tmp_path/"run", validation, [])
    assert not (tmp_path/"run").exists()
