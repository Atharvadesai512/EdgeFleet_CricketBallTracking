from pathlib import Path
from tempfile import TemporaryDirectory
import os
import unittest

import torch

from data_prep.evaluate_annotation_candidate import inspect_checkpoint,operating_point,scores,export_inference_checkpoint
from data_prep.evaluate_tracking_candidate import score_trace


def predicted(box,confidence=.8,rejection=None):
    return {'box':box,'confidence':confidence,'appearance_rejection':rejection}


class CandidateEvaluationTests(unittest.TestCase):
    def test_duplicate_ball_and_absent_frame_predictions_count_as_false_positives(self):
        rows=[{'target':[10,10,20,20],'detections':[
            predicted([10,10,20,20]),predicted([10,10,20,20],.7)]},
              {'target':None,'detections':[predicted([30,30,40,40])]}]
        result=operating_point(rows,.1)
        self.assertEqual(result['tp_iou50'],1)
        self.assertEqual(result['fp_iou50'],2)
        self.assertEqual(result['center_coverage_frames'],1)
        self.assertEqual(result['negative_frames_with_detections'],1)

    def test_appearance_does_not_disguise_box_localization_errors_as_true_positives(self):
        rows=[{'target':[10,10,20,20],'detections':[
            predicted([0,0,30,30],.8),predicted([10,10,20,20],.7,'colour')]}]
        raw=operating_point(rows,.1)
        filtered=operating_point(rows,.1,appearance=True)
        self.assertEqual(raw['tp_iou50'],1)
        self.assertEqual(filtered['tp_iou50'],0)
        self.assertEqual(filtered['center_coverage_frames'],1)
        self.assertEqual(filtered['fp_iou50'],1)

    def test_precision_recall_scoring_handles_no_predictions(self):
        rows=[{'target':[10,10,20,20],'detections':[]}]
        self.assertEqual(scores(rows),{'map50':0.,'map50_95':0.})
        self.assertEqual(operating_point(rows,.1)['recall_iou50'],0)

    def test_unknown_checkpoint_function_is_rejected_before_loading(self):
        with TemporaryDirectory() as folder:
            checkpoint=Path(folder)/'unsupported.pt'
            torch.save({'model':os.system},checkpoint)
            with self.assertRaisesRegex(ValueError,'Unsupported checkpoint global'):
                inspect_checkpoint(checkpoint)
            with self.assertRaisesRegex(ValueError,'Unsupported checkpoint global'):
                export_inference_checkpoint(checkpoint,Path(folder)/'export.pt')

    def test_training_namespace_is_only_allowed_for_explicit_inference_export(self):
        from ultralytics.utils import IterableSimpleNamespace
        with TemporaryDirectory() as folder:
            source=Path(folder)/'epoch0.pt'
            destination=Path(folder)/'inference.pt'
            model=torch.nn.Linear(2,1)
            model.names={0:'sports ball'}
            model.args=IterableSimpleNamespace(imgsz=960)
            torch.save({'ema':model,'model':None,'epoch':0,'optimizer':{'unused':torch.ones(3)}},source)
            before=source.read_bytes()
            with self.assertRaisesRegex(ValueError,'Unsupported checkpoint global'):
                inspect_checkpoint(source)
            result=export_inference_checkpoint(source,destination)
            self.assertEqual(result['source_epoch_zero_based'],0)
            self.assertEqual(result['source_weights'],'ema')
            self.assertTrue(inspect_checkpoint(destination)['restricted_load'])
            self.assertNotIn('ultralytics.utils.IterableSimpleNamespace',torch.serialization.get_unsafe_globals_in_checkpoint(destination))
            self.assertEqual(source.read_bytes(),before)
            with self.assertRaises(FileExistsError):
                export_inference_checkpoint(source,destination)

    def test_tracking_scores_exclude_estimates_and_other_paths(self):
        labels={n:{'box_px':[10,10,20,20]} for n in range(4)}
        rows=[{'frame':n,'primary_path_id':1,'observations':[
            {'id':1,'box':[10,10,20,20]}, {'id':2,'box':[10,10,20,20]}]} for n in range(4)]
        rows[3]['observations'][0]['box']=[100,100,110,110]
        fitted={(n,1):{'kind':kind} for n,kind in enumerate(
            ('smoothed_measurement','interpolated','rejected','smoothed_measurement'))}
        result=score_trace(rows,fitted,labels)
        self.assertEqual(result['correct_observed_frames'],[0])
        self.assertEqual(result['missed_positive_frames'],[1,2,3])
        self.assertEqual(result['incorrect_observed_frames'],[3])

    def test_tracking_counts_a_primary_measurement_on_an_absent_frame_as_wrong(self):
        result=score_trace([{'frame':4,'primary_id':3,'observations':[
            {'id':3,'box':[1,1,5,5]}]}],{(4,3):{'kind':'smoothed_measurement'}},
            {4:{'box_px':None}})
        self.assertEqual(result['correct_observed_frames'],[])
        self.assertEqual(result['incorrect_observed_frames'],[4])

    def test_missing_trace_frames_are_missed_ball_frames(self):
        result=score_trace([],{}, {5:{'box_px':[10,10,20,20]},6:{'box_px':None}})
        self.assertEqual(result['correct_observed_frames'],[])
        self.assertEqual(result['missed_positive_frames'],[5])


if __name__=='__main__': unittest.main()
