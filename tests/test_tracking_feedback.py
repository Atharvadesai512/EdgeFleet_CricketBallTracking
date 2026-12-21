import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from backend.server import TrackingFeedbackRequest, get_tracking_feedback, save_tracking_feedback


class TrackingFeedbackTests(unittest.TestCase):
    def test_gap_links_precede_ratings_and_respect_holdouts(self):
        identifier = "c" * 32
        job = dict(id=identifier, status="finished", source_sha256="digest", fps=25)
        frames = [dict(frame=f, primary_id=1, observations=[
            dict(id=1, box=[10, 20, 14, 26], confidence=.8)]) for f in (78, 81)]
        with TemporaryDirectory() as folder:
            trace = Path(folder)/"sessions"/"tracking_runs"/f"ball_track_{identifier}.tracks.jsonl"
            trace.parent.mkdir(parents=True)
            trace.write_text("".join(json.dumps(r)+"\n" for r in frames), encoding="utf-8")
            with (patch("backend.server.Path", side_effect=lambda *p: Path(folder, *p)),
                  patch("backend.server.ball_tracking_status", return_value=job),
                  patch("backend.server.annotation_store") as labels):
                labels.recording_role.return_value = None
                labels.records.return_value = []
                self.assertEqual(get_tracking_feedback(identifier)["gaps"], [dict(frame=79, time_s=79/25)])
                labels.records.return_value = [dict(frame_exact=True, source_key="digest", frame=79)]
                self.assertFalse(get_tracking_feedback(identifier)["gaps"])
                labels.records.return_value = []
                labels.recording_role.return_value = dict(role="test")
                self.assertFalse(get_tracking_feedback(identifier)["gaps"])
                self.assertFalse((trace.parent.parent/"tracking_feedback").exists())

    def test_review_persists_exact_source_model_and_trace_without_training(self):
        identifier = "a" * 32
        job = {"id": identifier, "video_id": "upload:clip.mp4", "model": "y26",
               "status": "finished", "checkpoint_sha256": "checkpoint-digest",
               "start_s": 1.0, "end_s": 6.0}
        original = Path.cwd()
        with TemporaryDirectory() as folder:
            os.chdir(folder)
            try:
                source = Path("clip.mp4")
                source.write_bytes(b"source clip")
                trace = Path("sessions/tracking_runs") / f"ball_track_{identifier}.tracks.jsonl"
                trace.parent.mkdir(parents=True)
                trace.write_text('{"frame": 1}\n', encoding="utf-8")
                with patch("backend.server.ball_tracking_status", return_value=job), \
                     patch("backend.server.view", return_value=SimpleNamespace(video_path=source)):
                    self.assertIsNone(get_tracking_feedback(identifier)["rating"])
                    record = save_tracking_feedback(identifier, TrackingFeedbackRequest(rating="good"))
                    self.assertEqual(record["rating"], "good")
                    self.assertEqual(record["model"], "y26")
                    self.assertEqual(record["checkpoint_sha256"], "checkpoint-digest")
                    self.assertEqual(len(record["trace_sha256"]), 64)
                    self.assertEqual(get_tracking_feedback(identifier)["rating"], "good")
                    updated = save_tracking_feedback(identifier, TrackingFeedbackRequest(
                        rating="needs_correction", note="Followed a reflection"))
                    self.assertEqual(updated["created_at"], record["created_at"])
                    self.assertEqual(updated["note"], "Followed a reflection")
                    self.assertEqual(json.loads(Path("sessions/tracking_feedback", f"{identifier}.json")
                                                .read_text())["rating"], "needs_correction")
            finally:
                os.chdir(original)


if __name__ == "__main__":
    unittest.main()
