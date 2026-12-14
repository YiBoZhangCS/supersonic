import gzip
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from deploy.gap import candidate, measures, r5, read, replay, response
from deploy.leg_stream import feedback, require_release
from deploy.supported import ASSET, BUNDLE, STAGES, pack, reference, run
from supersonic.asset import BODY30, REST


class Probe(unittest.TestCase):
    def test_delay_and_excursion(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=500)
        y = np.r_[np.zeros(3), x[:-3]]
        self.assertEqual(response(x, y)["lag_ms"], 15)
        self.assertIsNone(response(x * 0, y)["lag_ms"])
        self.assertAlmostEqual(response(x, x + 0.2)["overshoot_rad"], 0.2)

    def test_groups_and_site_block(self):
        for stage in STAGES:
            with self.assertRaises(SystemExit):
                require_release(stage)
        self.assertEqual(pack(np.arange(30), "whole")["head"], [1, 0])
        self.assertEqual(set(pack(np.arange(30), "lower")), {"left_leg", "right_leg"})

    @unittest.skipUnless(BUNDLE.exists(), "PC config")
    def test_candidate(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "test.json"
            with self.assertRaises(ValueError):
                candidate(BUNDLE, "left_knee_pitch", "armature", -1, "invalid", out)
            self.assertFalse(out.exists())
            candidate(
                BUNDLE, "left_knee_pitch", "armature", 0.04, "synthetic test", out
            )
            table = json.loads(out.read_text())["joints"]
            self.assertEqual(table["left_knee_pitch"]["armature"], 0.04)
            self.assertEqual(table["left_knee_pitch"]["kp"], 300)
            self.assertEqual(len(table), 30)

    @unittest.skipUnless(ASSET.exists(), "PC mapping")
    def test_r5_offline(self):
        from deploy.leg_stream import SERVER, owner_args
        from deploy.supported import CONFIG, MANIFEST, PILOT, SLOTS, PilotMapping

        m = PilotMapping(PILOT)
        raw = m.forward(REST)
        flat = np.array([raw[k] for k in m.names])
        obs = dict(pos_frame="r5", n_dof=30, **{k: flat[sl] for k, sl in SLOTS.items()})
        head = {
            "schema": "supported-v2",
            "stage": "lower",
            "server_sha256": SERVER,
            "manifest_sha256": MANIFEST,
            "motor_config_sha256": CONFIG,
            "server_args": owner_args("lower"),
            "motors": m.names,
            "frames": 3,
            "online_policy": False,
        }
        rows = []
        for i in range(6):
            t = i * 10_000_000
            rows.append(
                {
                    "kind": "state",
                    "seq": i,
                    "source_ns": t,
                    "observation": dict(obs, t=t / 1e9, seq=i),
                }
            )
            if i % 2 == 0:
                rows.append(
                    {
                        "kind": "request",
                        "frame": i // 2,
                        "seq_before": i,
                        "wall_ns": t + 1,
                        "send_ns": t + 1,
                        "tcp": pack(flat, "lower"),
                        "target_q_rad": REST,
                    }
                )
                rows.append(
                    {"kind": "ack", "frame": i // 2, "reply": "ok", "done_ns": t + 1000}
                )
        end = {"samples": 6, "frames": 3, "reason": "trajectory_sent"}
        d = r5(head, rows, end)
        self.assertIsNone(d["saturation"])
        self.assertEqual(d["q"].shape, (11, 30))
        rows[2]["reply"] = "fault"
        with self.assertRaises(ValueError):
            r5(head, rows, end)

    def test_timeout(self):
        class Silent:
            def poll(self, timeout):
                return False

        with self.assertRaises(TimeoutError):
            feedback(Silent())

    def test_file(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "custom.npz"
            q = np.stack([REST, REST + 0.001])
            np.savez(p, fps=50, joint_names=BODY30, joint_pos=q)
            np.testing.assert_array_equal(
                reference(p, "lower", REST)[1, 12:], REST[12:]
            )
            np.testing.assert_array_equal(
                reference(p, "upper", REST)[1, :14], REST[:14]
            )
            np.testing.assert_array_equal(reference(p, "whole", REST), q)
            for names, hz in [(BODY30, 100), (BODY30[::-1], 50), (BODY30, 50)]:
                np.savez(
                    p,
                    fps=hz,
                    joint_names=names,
                    joint_pos=q
                    if hz != 50 or names != BODY30
                    else np.full_like(q, np.nan),
                )
                with self.assertRaises(ValueError):
                    reference(p, "whole", REST)

    @unittest.skipUnless(
        ASSET.exists() and (BUNDLE / "motion.onnx").exists(), "PC fixture"
    )
    def test_short_physics_and_tamper(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "test.npz"
            q = np.tile(REST, (5, 1))
            q[2, 16] += 0.002
            np.savez(p, fps=50, joint_names=BODY30, joint_pos=q)
            log = run("upper", p, Path(root))
            h, d, cfg = read(log, BUNDLE)
            self.assertEqual(d["q"].shape, (16, 30))
            scores = list(measures(d, replay(h, d, cfg)))
            self.assertEqual(max(x["gap_rmse_rad"] for x in scores), 0)
            self.assertIsNone(scores[14]["saturation_fraction"])
            with gzip.open(log, "rt") as f:
                rows = [json.loads(line) for line in f]
            self.assertIsNone(rows[1]["actual_action"])
            rows[2]["tick"] = 99
            with gzip.open(log, "wt") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            with self.assertRaisesRegex(ValueError, "clock"):
                read(log, BUNDLE)

    @unittest.skipUnless(BUNDLE.exists(), "PC manifest")
    def test_passive_is_not_applied(self):
        m = json.loads((BUNDLE / "manifest.json").read_text())
        h = {
            "kind": "header",
            "schema": 1,
            "mode": "passive8848",
            "enabled": False,
            "body30": BODY30,
            "stage": "upper",
            "config": m["sha256"]["config.json"],
            "model": m["sha256"]["motion.onnx"],
            "train_sha": m["train_sha"],
        }
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "passive.jsonl.gz"
            with gzip.open(path, "wt") as f:
                f.write(json.dumps(h) + "\n")
                for i in range(5):
                    f.write(
                        json.dumps(
                            {
                                "kind": "sample",
                                "seq": i,
                                "source_ns": 10000000 * i,
                                "q": REST.tolist(),
                                "dq": [0] * 30,
                                "gyro": [0] * 3,
                                "acc": [0] * 3,
                                "action": [1] * 30,
                                "actual_target": None,
                                "applied_tau": None,
                                "target": [0] * 30,
                            }
                        )
                        + "\n"
                    )
                f.write(json.dumps({"kind": "end", "samples": 5}) + "\n")
            _, d, _ = read(path, BUNDLE)
            self.assertNotIn("actual_target", d)
            self.assertAlmostEqual(d["time"][-1], 0.04)


if __name__ == "__main__":
    unittest.main()
