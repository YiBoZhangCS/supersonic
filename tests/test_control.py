import unittest

import numpy as np

from supersonic.control import (
    BODY,
    BODY30,
    GROUP_IDX,
    HEAD,
    Drives,
    Shadow,
    validate_motion,
)


class Zero:
    def run(self, _, inputs):
        self.x = inputs["input"]
        return [np.zeros((1, 30), dtype="f")]


class Contract(unittest.TestCase):
    def setUp(self):
        self.drives = Drives(
            {
                n: dict(kp=2, kd=1, effort=5, stall=10, velocity=1, scale=0.2)
                for n in BODY30
            }
        )
        self.motion = dict(
            joint_names=BODY30,
            fps=50,
            joint_pos=np.zeros((10, 30)),
            joint_vel=np.zeros((10, 30)),
            root_quat_w=np.tile([1.0, 0, 0, 0], (10, 1)),
        )

    def test_routing(self):
        self.assertEqual(GROUP_IDX["waist"].tolist(), [13, 12])
        self.assertEqual(HEAD.tolist(), [14, 15])
        self.assertEqual(sorted(np.concatenate(list(GROUP_IDX.values()))), list(BODY))
        for stage, groups in [
            ("upper", {"arm"}),
            ("lower", {"leg"}),
            ("full", set(GROUP_IDX)),
        ]:
            net = Zero()
            s = Shadow(net, self.drives, self.motion, stage)
            for i in range(5):
                result = s.update(
                    np.zeros(30),
                    np.zeros(30),
                    [1, 0, 0, 0],
                    np.zeros(3),
                    fingers=np.arange(12),
                )
                self.assertEqual(result["frame"], i // 4)
                self.assertEqual(set(result["groups_nm"]), groups)
                self.assertEqual(result["finger_bypass"], list(range(12)))
                self.assertEqual(net.x.shape, (1, 1620))
                self.assertEqual(result["head_rad"] is None, stage == "lower")

    def test_reject(self):
        with self.assertRaises(ValueError):
            validate_motion(dict(self.motion, joint_names=BODY30[::-1]))
        with self.assertRaises(ValueError):
            self.drives.target(np.full(30, np.nan))
        with self.assertRaises(ValueError):
            self.drives.target(np.zeros(42))
        _, tau = self.drives.pd(np.ones(30) * 2, np.zeros(30), np.ones(30))
        self.assertTrue((tau == 0).all())
