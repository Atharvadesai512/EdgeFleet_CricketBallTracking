import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
import torch

from data_prep.export_tracknet import export_sequences,sequence_runs
from data_prep.train_tracknet import Sequences,initialize,heatmap_loss
from third_party.tracknet_v3.model import TrackNet


def label(source,frame,kind="ball",exact=True):
    return {"id":f"{source}-{frame}","source_key":source,"group":source,"frame":frame,
            "video_id":source,"time_s":frame/30,"fps":30,"frame_exact":exact,"kind":kind,
            "box_px":[20,12,24,16] if kind=="ball" else None,"width":64,"height":32,
            "image":f"images/{source}-{frame}.png"}


class TrackNetDataTests(unittest.TestCase):
    def test_unknown_frames_split_sequences_instead_of_becoming_negatives(self):
        rows=[label("a",i) for i in (0,1,2,4,5,6)]
        rows.append(label("a",3,exact=False))
        rows += [label("b",i) for i in range(3)]
        runs=sequence_runs(rows,3)
        self.assertEqual([[r["frame"] for r in run] for run in runs],[[0,1,2],[4,5,6],[0,1,2]])
        self.assertEqual({r["source_key"] for r in runs[0]},{"a"})

    def test_export_keeps_sources_separate_and_targets_only_explicit_no_ball(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);labels=root/"labels";labels.mkdir();(labels/"images").mkdir()
            rows=[label(source,i,"no_ball" if i==1 else "ball") for source in ("a","b") for i in range(3)]
            rows.append(label("a",4,exact=False))
            for row in rows:
                cv2.imwrite(str(labels/row["image"]),np.full((32,64,3),120,np.uint8))
            (labels/"annotations.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
            info=export_sequences(labels,root/"export")
            self.assertTrue(info["ready"])
            self.assertFalse(set(info["train"]["source_keys"])&set(info["val"]["source_keys"]))
            self.assertEqual(info["excluded_inexact_frames"],1)
            dataset=Sequences(root/"export","train",(64,32))
            images,maps,points,visible=dataset[0]
            self.assertEqual(tuple(images.shape),(9,32,64))
            self.assertEqual(visible.tolist(),[True,False,True])
            self.assertEqual(float(maps[1].sum()),0)
            self.assertEqual(points[0].tolist(),[22,14])
            self.assertGreater(float(maps[0,14,22]),.99)
            with self.assertRaises(FileExistsError): export_sequences(labels,root/"export")

    def test_temporal_model_forward_loss_gradient_and_lineage_guard(self):
        torch.set_num_threads(min(2,torch.get_num_threads()))
        model=TrackNet(9,3)
        image=torch.rand(1,9,32,64)
        output=model(image)
        self.assertEqual(tuple(output.shape),(1,3,32,64))
        target=torch.zeros_like(output);target[:,:,12:16,20:24]=1
        loss=heatmap_loss(output,target);loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(model.predictor.weight.grad).all())
        with TemporaryDirectory() as folder:
            path=Path(folder)/"seed.pt"
            torch.save({"model":{},"training_source_keys":["validation"]},path)
            with self.assertRaisesRegex(ValueError,"validation recording"):
                initialize(model,path,False,["validation"])


if __name__=="__main__": unittest.main()
