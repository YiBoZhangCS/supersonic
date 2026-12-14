import gzip
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from supersonic.asset import BODY30, REST
from supersonic.compare import fit_axis, identify, load
from supersonic.control import BODY, GROUP_IDX, HEAD, Drives
from supersonic.dispatch import Routing


class Deploy(unittest.TestCase):
    def test_response(self):
        def gen(seed):
            u = np.random.default_rng(seed).normal(size=1000)
            y = np.zeros_like(u)
            for i in range(3, len(y)):
                y[i] = 0.6 * y[i - 1] + 0.38 * u[i - 3] + 0.01
            return u, y, np.zeros_like(u)

        r = fit_axis(*gen(1), gen(2))
        self.assertEqual(r["lag_ms"], 15)
        self.assertAlmostEqual(r["dc_gain"], 0.95)
        self.assertEqual(r["status"], "candidate")
        z = np.zeros(300)
        self.assertNotEqual(fit_axis(z, z, z, gen(2))["status"], "candidate")
        replay = ({"mode": "replay"}, {}, None)
        with self.assertRaises(ValueError):
            identify(replay, replay)

    def test_reject_passive(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "shadow.jsonl.gz"
            cfg = Path(td) / "config.json"
            cfg.write_text("{}")
            with gzip.open(p, "wt") as f:
                f.write(
                    json.dumps(dict(kind="header", schema=1, mode="passive8848")) + "\n"
                )
            with self.assertRaises(ValueError):
                load(p, cfg)
            with self.assertRaises(ValueError):
                load(p.with_suffix(".partial"), cfg)

    def test_no_write_even_for_valid_input(self):
        def blocks(q, active):
            for i, s in [(21, "l"), (28, "r")]:
                yield [], [i - 2], [s + "_elbow"], np.array([[0.02]])
                yield (
                    [],
                    [i, i + 1],
                    [s + "_wrist_pitch", s + "_wrist_roll"],
                    np.eye(2) * 0.02,
                )

        mapping = SimpleNamespace(
            m=SimpleNamespace(jnt_range=np.tile([-2.0, 2.0], (31, 1))),
            sign=dict.fromkeys(BODY30, 1),
            linear=SimpleNamespace(WRIST_PITCH_JOINT_SIGN=-1),
            blocks=blocks,
        )
        drives = Drives(
            {
                n: dict(kp=1, kd=1, effort=5, stall=10, velocity=2, scale=1)
                for n in BODY30
            }
        )
        router = Routing(mapping, drives)
        a = np.arange(30) * 0.01
        target = drives.target(a)
        p = dict(
            target=target,
            action=a,
            pd_limited=a[BODY],
            head_rad=target[HEAD],
            groups_nm={k: a[ids] for k, ids in GROUP_IDX.items()},
        )
        r = router.inspect(REST, np.zeros(30), p)
        self.assertFalse(r["writable"])
        self.assertIsNone(r["finger_control"])
        np.testing.assert_allclose(r["arm_rod_slots"], a[[19, 22, 21, 26, 29, 28]] * 50)
        np.testing.assert_allclose(r["joint"]["waist"]["effort_nm"], a[[13, 12]])
        p["groups_nm"]["leg"] = a[:12][::-1]
        with self.assertRaises(ValueError):
            router.inspect(REST, np.zeros(30), p)
