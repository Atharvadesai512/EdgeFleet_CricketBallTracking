import copy
import unittest

from data_prep.cached_kalman_search import step, evaluate


CONFIG = {'source':'coco','init_conf':.1,'continue_conf':.01,
          'max_candidates':5,'process_noise':1.,'measurement_noise':16.,
          'gate':9.21,'max_missed':3,'max_log_area_change':1.2,
          'beam_width':3,'confidence_weight':.5}


class CachedKalmanSearchTests(unittest.TestCase):
    def test_ground_truth_is_not_used_for_candidate_selection(self):
        rows=[]
        for frame in range(5):
            box=[10+frame*3,20,16+frame*3,26]
            rows.append({'frame':frame,'target':box,'models':{'coco':{'detections':[
                {'box':box,'confidence':.8}]}}})
        original=step(rows,CONFIG)
        changed=copy.deepcopy(rows)
        for row in changed:
            row['target']=[800,800,820,820]
        second=step(changed,CONFIG)
        self.assertEqual(original[0],second[0])
        self.assertEqual(original[1],second[1])

    def test_predicted_gaps_are_not_counted_as_observations(self):
        rows=[{'frame':i,'target':[10+i,10,20+i,20]} for i in range(3)]
        score=evaluate(rows,{0:{'box':[10,10,20,20]}})
        self.assertEqual(score['correct_observed'],1)
        self.assertEqual(score['observed_frames'],1)


if __name__=='__main__':
    unittest.main()
