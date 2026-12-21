import copy
import unittest

import numpy as np

from umpire.trajectory import build_trajectories


def observation(frame, x, y, identity=1):
    return {"frame":frame, "primary_id":identity,
            "observations":[{"id":identity, "box":[x-5,y-5,x+5,y+5], "confidence":.8}]}


class TrajectoryTests(unittest.TestCase):
    def test_smoothing_reduces_position_error_and_jitter_on_noisy_flight(self):
        rng = np.random.default_rng(7)
        truth = np.column_stack([30+5*np.arange(50), 80+2*np.arange(50)])
        measured = truth+rng.normal(0,3,truth.shape)
        rows = [observation(i,*point) for i,point in enumerate(measured)]
        original = copy.deepcopy(rows)
        fitted, _ = build_trajectories(rows,{1},30,1920)
        smoothed = np.array([fitted[(i,1)]["point"] for i in range(50)])
        self.assertLess(np.mean((smoothed[2:-2]-truth[2:-2])**2), np.mean((measured[2:-2]-truth[2:-2])**2))
        self.assertLess(np.linalg.norm(np.diff(smoothed,n=2,axis=0)), np.linalg.norm(np.diff(measured,n=2,axis=0)))
        self.assertEqual(rows,original)

    def test_short_gaps_are_estimates_without_extrapolated_endpoints(self):
        rows = [observation(i,20+i*8,50+i*2) for i in (10,11,14,15,16)]
        fitted, stats = build_trajectories(rows,{1},30,1920)
        self.assertEqual(fitted[(12,1)]["kind"],"interpolated")
        self.assertIsNone(fitted[(12,1)]["raw_point"])
        self.assertEqual(stats["interpolated_positions"],2)
        self.assertNotIn((9,1),fitted)
        self.assertNotIn((17,1),fitted)

    def test_long_gaps_are_not_connected(self):
        rows = [observation(i,20+i*8,50) for i in (0,1,2,20,21,22)]
        fitted,_ = build_trajectories(rows,{1},30,1920)
        self.assertNotIn((10,1),fitted)
        self.assertNotEqual(fitted[(2,1)]["segment"],fitted[(20,1)]["segment"])

    def test_bounce_is_anchored_and_keeps_direction_change(self):
        rows = [observation(i,20+i*12,100+10*i if i<=6 else 160-10*(i-6)) for i in range(13)]
        fitted,_ = build_trajectories(rows,{1},30,1920)
        np.testing.assert_allclose(fitted[(6,1)]["point"],[92,160])
        self.assertLess(fitted[(5,1)]["point"][1],fitted[(6,1)]["point"][1])
        self.assertLess(fitted[(7,1)]["point"][1],fitted[(6,1)]["point"][1])
        self.assertNotEqual(fitted[(5,1)]["segment"],fitted[(7,1)]["segment"])

    def test_isolated_spike_is_rejected_but_vertical_bounce_is_retained(self):
        rows = [observation(i,50+i*10,60 if i!=5 else 300) for i in range(11)]
        fitted,stats = build_trajectories(rows,{1},30,1920)
        self.assertEqual(stats["rejected_trajectory_spikes"],1)
        self.assertEqual(fitted[(5,1)]["kind"],"interpolated")
        self.assertLess(abs(fitted[(5,1)]["point"][1]-60),5)
        bounce = [observation(i,50,100+10*i if i<=6 else 160-10*(i-6)) for i in range(13)]
        fitted,stats = build_trajectories(bounce,{1},30,1920)
        self.assertEqual(stats["rejected_trajectory_spikes"],0)
        self.assertEqual(fitted[(6,1)]["kind"],"smoothed_measurement")
        np.testing.assert_allclose(fitted[(6,1)]["point"],[50,160])

    def test_rejected_spike_does_not_fill_an_overlong_gap(self):
        rows = [observation(i,50+i*10,300 if i==4 else 60) for i in (0,1,4,7,8)]
        fitted,stats = build_trajectories(rows,{1},30,1920)
        self.assertEqual(stats["rejected_trajectory_spikes"],1)
        self.assertEqual(fitted[(4,1)]["kind"],"rejected")
        self.assertIsNone(fitted[(4,1)]["point"])
        self.assertNotIn((3,1),fitted)


if __name__ == "__main__":
    unittest.main()
