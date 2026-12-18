"""Regression checks for shared behavior policy and evaluation statistics."""
import random
import unittest
import numpy as np
from run_v23 import r
from report_v25_matrix import ci, interval, episode_count


class Regression(unittest.TestCase):
    def test_zero_threshold_does_not_randomize_close_scores(self):
        rng = random.Random(7)
        self.assertEqual({r.select_q_action([1.,1.0000001,0.],rng) for _ in range(100)}, {1})

    def test_threshold_never_selects_outside_candidates(self):
        rng = random.Random(7)
        selected = {r.select_q_action([1.,.95,.5],rng,threshold=.1) for _ in range(100)}
        self.assertEqual(selected,{0,1})

    def test_training_and_evaluation_use_same_selector(self):
        rng1, rng2 = random.Random(13), random.Random(13)
        q = np.array([.1,.2,.25])
        for _ in range(100):
            self.assertEqual(r.select_q_action(q,rng1,threshold=.1),
                             r.select_q_action(q.reshape(1,3),rng2,threshold=.1))

    def test_single_seed_has_no_confidence_interval(self):
        self.assertEqual(ci([3]),[3.,None,None])
        self.assertEqual(interval([3]),'样本不足')

    def test_actual_episode_denominator(self):
        self.assertEqual(episode_count({'actions': [[[0,1]],[[0,2]]]}),2)

    def test_invalid_scores_rejected(self):
        with self.assertRaises(ValueError):
            r.select_q_action([float('nan'),1],random.Random())


if __name__ == '__main__':
    unittest.main()
