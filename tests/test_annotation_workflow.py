import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
import zipfile
from io import BytesIO

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from backend.annotation_api import make_annotation_router
from data_prep.train_ball_yolo26 import checkpoint_lineage
from umpire.annotation_store import AnnotationStore, FrameReader, source_key, split_records


class AnnotationWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.video = self.root / "source.avi"
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
        for frame in range(30):
            writer.write(np.full((48, 64, 3), frame * 7, np.uint8))
        writer.release()
        self.store = AnnotationStore(self.root / "annotations")
        self.image = np.zeros((48, 64, 3), np.uint8)

    def tearDown(self):
        self.temporary.cleanup()

    def save(self, frame, kind="ball", path=None, group=""):
        path = path or self.video
        return self.store.save(path, path.name, frame, 10, kind,
                               [10, 12, 18, 20] if kind == "ball" else None, self.image, group)

    def test_exact_frame_forward_backward_and_invalid_ordinal(self):
        reader = FrameReader()
        try:
            for index in (0, 15, 16, 3, 29):
                self.assertAlmostEqual(float(reader.read(self.video, index).mean()), index * 7, delta=2)
            for index in (-1, .5, 30):
                with self.assertRaises(ValueError):
                    reader.read(self.video, index)
        finally:
            reader.close()

    def test_relabel_and_renamed_copy_do_not_duplicate_source_frame(self):
        old = self.save(5)
        duplicate = self.root / "copy.avi"
        shutil.copy2(self.video, duplicate)
        replacement = self.save(5, "no_ball", duplicate)
        self.assertEqual(old["id"], replacement["id"])
        self.assertEqual(len(self.store.records()), 1)
        self.assertEqual((self.store.root / replacement["label"]).read_text(), "")
        self.assertTrue((self.store.root / "annotations.before_frame_studio.jsonl").exists())

    def test_partial_snapshot_has_disjoint_split_and_preserves_gap_labels(self):
        for frame in range(15):
            self.save(frame)
        result = self.store.snapshot()
        self.assertTrue(result["ready"])
        self.assertEqual(result["mode"], "temporal_pilot")
        folder = self.store.root / "snapshots" / result["id"]
        rows = [json.loads(line) for line in (folder / "annotations.jsonl").read_text().splitlines()]
        train = {r["frame"] for r in rows if r["split"] == "train"}
        val = {r["frame"] for r in rows if r["split"] == "val"}
        self.assertGreater(min(val) - max(train), 3)
        sources, groups = checkpoint_lineage(folder, str(self.root / "seed.pt"))
        self.assertEqual(sources, [source_key(self.video)])
        self.assertEqual(groups, [rows[0]["group"]])
        self.assertEqual(len(rows), 15)
        for row in rows:
            self.assertTrue((folder / row["image"]).is_file())
            self.assertTrue((folder / row["label"]).is_file())
        old_label = (folder / rows[0]["label"]).read_text()
        self.save(rows[0]["frame"], "no_ball")
        self.assertEqual((folder / rows[0]["label"]).read_text(), old_label)

    def test_single_positive_never_mirrors_training_into_validation(self):
        self.save(8)
        train, val, info = split_records(self.store.records())
        self.assertFalse(info["ready"])
        self.assertEqual(len(train), 1)
        self.assertEqual(val, [])

    def test_recording_groups_stay_together(self):
        for frame in (1, 5, 12):
            self.save(frame, group="match-a")
        second = self.root / "other.avi"
        second.write_bytes(b"different source identity")
        self.save(1, path=second, group="match-b")
        train, val, info = split_records(self.store.records())
        self.assertTrue(info["ready"])
        self.assertTrue({r["source_key"] for r in train}.isdisjoint(r["source_key"] for r in val))
        self.assertEqual({r["group"] for r in val}, {"match-b"})

    def test_frame_api_save_auto_advance_stop_resume_and_export(self):
        app = FastAPI()
        router, store, _, _ = make_annotation_router(SimpleNamespace(video_dirs=str(self.root)), self.root / "api_labels")
        app.include_router(router)

        @app.exception_handler(ValueError)
        async def invalid(request, exc):
            return JSONResponse({"detail": str(exc)}, status_code=400)

        prefix = "/api/umpire/annotation"
        payload = {"video_id": self.video.as_posix(), "frame": 4, "start_frame": 2, "end_frame": 18,
                   "kind": "ball", "box": [10, 12, 18, 20]}
        with TestClient(app) as client:
            frame = client.get(prefix + "/frame", params={"video_id": payload["video_id"], "frame": 4})
            self.assertEqual(frame.status_code, 200)
            displayed = cv2.imdecode(np.frombuffer(frame.content, np.uint8), cv2.IMREAD_COLOR)
            saved = client.post(prefix + "/save", json=payload).json()
            self.assertEqual(saved["next_frame"], 5)
            saved_image = cv2.imread(str(store.root / saved["saved"]["image"]))
            np.testing.assert_array_equal(displayed, saved_image)
            self.assertEqual(client.post(prefix + "/save", json={**payload, "frame": 4.5}).status_code, 422)
            self.assertEqual(client.post(prefix + "/save", json={**payload, "frame": 30}).status_code, 400)
            self.assertEqual(client.post(prefix + "/save", json={**payload, "box": [60, 0, 70, 5]}).status_code, 400)
            draft = {"video_id": payload["video_id"], "frame": 5, "start_frame": 2, "end_frame": 18,
                     "paused": True, "draft": [1, 2, 6, 8], "group": "same-match"}
            self.assertEqual(client.post(prefix + "/progress", json=draft).status_code, 200)
            state = client.get(prefix + "/state", params={"video_id": payload["video_id"]}).json()
            self.assertEqual(state["progress"], draft)
            self.assertEqual(state["dataset"]["total"], 1)
            # Resume position survives a new store instance (server restart).
            self.assertEqual(AnnotationStore(store.root).progress(source_key(self.video)), draft)
            negative = client.post(prefix + "/save", json={**payload, "frame": 5, "kind": "no_ball", "box": None}).json()
            self.assertEqual(negative["next_frame"], 6)
            client.post(prefix + "/save", json={**payload, "frame": 18})
            state = client.get(prefix + "/state", params={"video_id": payload["video_id"], "frame": 18}).json()
            self.assertTrue(state["progress"]["paused"])
            self.assertEqual(state["progress"]["frame"], 18)
            self.assertEqual(state["label"]["frame"], 18)
            snapshot = client.post(prefix + "/prepare").json()
            response = client.get(prefix + "/snapshot/" + snapshot["id"] + "/export.zip")
            self.assertEqual(response.status_code, 200)
            with zipfile.ZipFile(BytesIO(response.content)) as archive:
                self.assertIn("ball_dataset/train_ball_yolo26.ipynb", archive.namelist())
                self.assertIn("ball_dataset/train_ball_yolo26.py", archive.namelist())
                self.assertEqual(json.loads(archive.read("ball_dataset/split.json"))["total"], 3)
                names = archive.namelist()
                images = [name for name in names if name.startswith("ball_dataset/images/") and name.endswith(".jpg")]
                labels = [name for name in names if name.startswith("ball_dataset/labels/") and name.endswith(".txt")]
                self.assertEqual((len(images), len(labels)), (3, 3))
                exported = [json.loads(line) for line in archive.read("ball_dataset/annotations.jsonl").decode().splitlines()]
                self.assertEqual({row["frame"] for row in exported}, {4, 5, 18})
                self.assertEqual(archive.read("ball_dataset/"+next(row["label"] for row in exported if row["kind"] == "no_ball")), b"")


if __name__ == "__main__":
    unittest.main()
