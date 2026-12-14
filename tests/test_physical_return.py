import os
from pathlib import Path
import unittest

import mujoco as mj
import numpy as np
import torch

from supersonic.asset import REST
from supersonic.physical_return import PhysicalReturn, normalized_return
from supersonic.rollout import scene
from supersonic.actuation import profile
from supersonic.ik import model


class PhysicalReturnTest(unittest.TestCase):
    def test_early_stop_keeps_full_denominator(self):
        r = normalized_return(torch.tensor([0.1, 0.1]), 5, 0.1)
        self.assertAlmostEqual(r["normalized_physical_return"], 0.5)
        with self.assertRaises(ValueError):
            normalized_return(torch.tensor([float("nan")]), 2, 0.1)
        with self.assertRaises(ValueError):
            normalized_return(torch.tensor([0.2]), 2, 0.1)

    @unittest.skipUnless(os.environ.get("K2_XML"), "needs K2 model")
    def test_reward_terms_and_action_rate(self):
        # Static FK fixture only, not a policy trajectory. The second control
        # repeats the same command, so action-rate cost must occur exactly once.
        path = Path(os.environ["K2_XML"])
        m = scene(path, profile(model(path)))
        score = PhysicalReturn(path, m)
        d = mj.MjData(m)
        d.qpos[7:] = REST
        mj.mj_forward(m, d)
        trace = np.tile(d.qpos, (3, 1))
        motion = dict(
            root_pos_w=trace[:, :3],
            root_quat_w=trace[:, 3:7],
            joint_pos=trace[:, 7:],
            root_lin_vel_w=np.zeros((3, 3)),
            root_ang_vel_w=np.zeros((3, 3)),
            joint_vel=np.zeros((3, 30)),
        )
        for _ in range(2):
            score.observe(d, np.ones(30))
        result = score.score(motion, trace)
        self.assertAlmostEqual(result["reward_ceiling"], 0.2)
        self.assertAlmostEqual(result["reward_terms"]["action_rate_l2"], -0.06)
        self.assertEqual(len(result["reward_terms"]), 8)
        for k, v in result["reward_terms"].items():
            if k.startswith("motion_"):
                self.assertAlmostEqual(v, score.terms[k].weight * 0.04, places=6)
        self.assertAlmostEqual(
            sum(result["reward_terms"].values()),
            result["physical_reward_sum"],
            places=6,
        )
        score.reset()
        self.assertEqual(len(score.steps), 0)
