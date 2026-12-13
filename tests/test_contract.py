import os
from pathlib import Path
import unittest
import tempfile
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from supersonic.asset import BODY30, BODY28, REST, audit, xml
from supersonic.actuation import profile
from supersonic.ik import fk, tree
from supersonic.motion import clip
from supersonic.catalog import split


class Contract(unittest.TestCase):
    def test_history_source_split(self):
        groups = {k: set() for k in ("test", "train")}
        actors = {k: set() for k in groups}
        for a in range(100):
            for s in range(100):
                key = split(str(a), str(s))
                self.assertEqual(key, split(str(a), str(s) + "_M"))
                if key in groups:
                    groups[key].add(s)
                    actors[key].add(a)
        for sets in [groups, actors]:
            self.assertTrue(sets["test"] and sets["train"])
            self.assertFalse(sets["test"] & sets["train"])

    def test_world_twist(self):
        rot = Rotation.from_euler("z", np.arange(20)[:, None] / 50) * Rotation.from_euler(
            "x", 0.7
        )
        x = clip(np.zeros((20, 3)), rot, np.tile(REST, (20, 1)), BODY30)
        np.testing.assert_allclose(
            x["root_ang_vel_w"], np.tile([0, 0, 1], (20, 1)), atol=1e-6
        )
        self.assertEqual(len(BODY28), 28)
        with self.assertRaises(ValueError):
            clip(np.zeros((20, 3)), rot, np.zeros((20, 42)), BODY30)

    @unittest.skipUnless(os.environ.get("K2_XML"), "set K2_XML to the authorized asset")
    def test_batch_fk_matches_physics(self):
        path = Path(os.environ["K2_XML"])
        m = mj.MjModel.from_xml_string(xml(path, floor=True))
        d = mj.MjData(m)
        rng = np.random.default_rng(1213)
        q = rng.uniform(*m.jnt_range[1:].T, size=(32, 30))
        root = Rotation.random(32, random_state=rng)
        base = rng.standard_normal((32, 3))
        pos, rot, _ = fk(tree(m), base, root.as_matrix(), q)
        for i in range(32):
            d.qpos[:] = np.r_[base[i], root[i].as_quat()[[3, 0, 1, 2]], q[i]]
            mj.mj_forward(m, d)
            ids = [m.body(n).id for n in BODY30]
            np.testing.assert_allclose(
                np.stack([pos[j][i] for j in range(30)]), d.xpos[ids], atol=1e-9
            )
            np.testing.assert_allclose(
                np.stack([rot[j][i] for j in range(30)]),
                d.xmat[ids].reshape(-1, 3, 3),
                atol=1e-9,
            )
        stats = audit(path)
        self.assertEqual(stats["rest_contacts"], 0)
        self.assertEqual(len(stats["bad_legacy_sensors"]), 3)
        self.assertAlmostEqual(stats["mjcf_mass"], 78.9721)
        self.assertEqual(
            sum(
                "finger" in m.geom(i).name or "thumb" in m.geom(i).name
                for i in range(m.ngeom)
            ),
            22,
        )
        self.assertEqual(tuple(profile(m)), BODY30)
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "cal.json"
            f.write_text('{"asset_sha256":"wrong"}')
            with self.assertRaises(ValueError):
                profile(m, f)
