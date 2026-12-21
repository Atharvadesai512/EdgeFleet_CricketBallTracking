"""Regression for focused training crops without validation leakage."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import json

import cv2
import numpy as np

from data_prep.train_ball_yolo26 import training_views, checkpoint_sources


class BallTrainingDataTests(unittest.TestCase):
    def test_pilot_checks_frame_gap_and_seed_before_allowing_shared_group(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            seed = root / "seed.pt"
            info = dict(mode="temporal_pilot", ready=True, train=2, val=1)
            rows = [dict(source_key="clip", group="match", split=part, frame=number, kind="ball")
                    for part, number in (("train", 20), ("train", 10), ("val", 24))]

            def check():
                (root / "split.json").write_text(json.dumps(info))
                (root / "annotations.jsonl").write_text("\n".join(map(json.dumps, rows)))
                return checkpoint_sources(root, str(seed))

            self.assertEqual(check(), ["clip"])
            for frame in (23, 20, 9, None):
                with self.subTest(frame=frame), self.assertRaisesRegex(ValueError, "gap"):
                    rows[-1]["frame"] = frame
                    check()
            rows[-1]["frame"] = 24
            rows[-1]["source_key"] = "another-trim"
            with self.assertRaisesRegex(ValueError, "Invalid temporal pilot"):
                check()
            rows[-1]["source_key"] = "clip"
            for mode in ("source_groups", "locked_source_groups"):
                info["mode"] = mode
                with self.assertRaisesRegex(ValueError, "recording group already used"):
                    check()
            info["mode"] = "temporal_pilot"
            for lineage in ({"training_groups": ["match"]}, {"training_source_keys": ["clip"]}):
                seed.with_suffix(".training.json").write_text(json.dumps(lineage))
                with self.assertRaisesRegex(ValueError, "already used"):
                    check()

    def test_renaming_the_group_does_not_allow_a_shared_source_in_a_locked_split(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "split.json").write_text(json.dumps({"mode": "locked_source_groups"}))
            rows = [dict(source_key="same-video", group=part, split=part) for part in ("train", "val")]
            (root / "annotations.jsonl").write_text("\n".join(map(json.dumps, rows)))
            with self.assertRaisesRegex(ValueError, "already used"):
                checkpoint_sources(root, str(root / "seed.pt"))

    def test_seed_training_source_cannot_be_reused_as_unseen_validation(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "seed.training.json").write_text(json.dumps({"training_source_keys": ["match-a"]}))
            rows = [{"source_key": "match-a", "split": "val"}, {"source_key": "match-b", "split": "train"}]
            annotations = root / "annotations.jsonl"
            annotations.write_text("\n".join(json.dumps(row) for row in rows))
            with self.assertRaisesRegex(ValueError, "already used"):
                checkpoint_sources(root, str(root / "seed.pt"))
            rows[0]["source_key"] = "match-c"
            annotations.write_text("\n".join(json.dumps(row) for row in rows))
            self.assertEqual(checkpoint_sources(root, str(root / "seed.pt")), ["match-a", "match-b"])

    def test_crop_preserves_ball_box_and_leaves_validation_untouched(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ("train", "val"):
                (root / "images" / split).mkdir(parents=True)
                (root / "labels" / split).mkdir(parents=True)
            image = np.zeros((480, 640, 3), np.uint8)
            image[230:250, 310:330] = (20, 245, 180)
            for split in ("train", "val"):
                cv2.imwrite(str(root / "images" / split / "ball.jpg"), image)
                (root / "labels" / split / "ball.txt").write_text("0 .5 .5 .03125 .04166667\n")
            before = (root / "images/val/ball.jpg").read_bytes()
            manifest, info = training_views(root, root / "derived")
            paths = manifest.read_text().splitlines()
            self.assertEqual(len(paths), 2)
            self.assertEqual(info["focused_crops"], 1)
            self.assertNotIn(str((root / "images/val/ball.jpg").resolve()), paths)
            self.assertEqual(before, (root / "images/val/ball.jpg").read_bytes())
            crop = cv2.imread(paths[1])
            label = (root / "derived/labels/train_crops/ball_focus.txt").read_text()
            _, cx, cy, w, h = map(float, label.split())
            height, width = crop.shape[:2]
            self.assertAlmostEqual(w*width, 20, places=3)
            self.assertAlmostEqual(h*height, 20, places=3)
            self.assertGreater(float(crop[round(cy*height), round(cx*width), 1]), 180)

    def test_bright_lookalike_in_empty_training_frame_gets_bounded_negative_crop(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ("train", "val"):
                (root / "images" / split).mkdir(parents=True)
                (root / "labels" / split).mkdir(parents=True)
            image = np.zeros((480, 640, 3), np.uint8)
            image[230:238, 320:328] = (180, 230, 230)
            cv2.imwrite(str(root / "images/train/empty.jpg"), image)
            (root / "labels/train/empty.txt").write_text("")
            cv2.imwrite(str(root / "images/train/ball.jpg"), image)
            (root / "labels/train/ball.txt").write_text("0 .5 .5 .02 .02\n")
            manifest, info = training_views(root, root / "derived")
            self.assertEqual(info["focused_hard_negatives"], 1)
            self.assertEqual(len(manifest.read_text().splitlines()), 4)
            self.assertEqual((root / "derived/labels/train_crops/empty_hardneg.txt").read_text(), "")


if __name__ == "__main__":
    unittest.main()
