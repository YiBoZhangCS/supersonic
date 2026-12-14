"""Read-only Pilot R5 conversion and SI virtual-work checks. Not a bus driver."""

import hashlib
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

from .asset import BODY30, xml
from .control import vector


class PilotMapping:
    def __init__(self, pilot):
        pilot = Path(pilot).resolve()
        for filename, digest in [
            (
                "observation_state_layout.py",
                "07d2846e0603f81f9c86a5a46820f8069ecdbfa70a7bc7e616ba5383180a9511",
            ),
            (
                "robot_pose.py",
                "10eba884ce51439052da8982fec6ba8cabe9d3715fb097529d5f1894bf63b517",
            ),
            (
                "linear_joint_convert.py",
                "32cb9ebba0415c79d0cf91677335efe46e3ae3828c617ff777969ec6a6c2e8f0",
            ),
        ]:
            if (
                hashlib.sha256(
                    (pilot / "robot_utils" / filename).read_bytes()
                ).hexdigest()
                != digest
            ):
                raise ValueError("Pilot version changed, re-audit")
        sys.path.insert(0, str(pilot))
        from robot_utils import linear_joint_convert as linear
        from robot_utils import robot_pose as pose
        from robot_utils.observation_state_layout import MOTOR_MONITOR_ROWS

        if Path(pose.__file__).resolve().parents[1] != pilot:
            raise ValueError("unexpected Pilot import")
        self.pose, self.linear = pose, linear
        self.names = tuple(n for _, n, _ in MOTOR_MONITOR_ROWS)
        self.m = mj.MjModel.from_xml_string(
            xml(pilot / "resources/models/full_body/1230-URDF-version-fixed.xml")
        )
        self.sign = pose.build_real_to_mujoco_sign(self.m)
        self.d = mj.MjData(self.m)

    def forward(self, q):
        self.d.qpos[7:] = vector(q, 30)
        return self.pose.mujoco_data_to_motor_readings(
            self.m,
            self.d,
            self.sign,
            {s: self.pose.read_arm_q(self.m, self.d, s) for s in ("left", "right")},
            include_legs=True,
        )

    def decode(self, r):
        # The publisher uses semantic slots thigh,knee (53,52 / 73,72),
        # not Pilot monitor's numeric aliases. Do not sort by integer ID.
        if r.get("pos_frame") != "r5":
            raise ValueError("not R5")
        flat = np.concatenate(
            [
                vector(r[k], n)
                for k, n in [
                    ("head", 2),
                    ("waist", 2),
                    ("left_arm", 7),
                    ("right_arm", 7),
                    ("left_leg", 6),
                    ("right_leg", 6),
                ]
            ]
        )
        raw = dict(zip(self.names, flat.tolist(), strict=True))
        for s in ("l", "r"):
            if (
                self.linear.try_wrist_rod_mm_to_angles_rad(
                    raw[s + "_wrist_pitch"], raw[s + "_wrist_roll"]
                )
                is None
            ):
                raise ValueError("invalid wrist pair")
        self.d.qpos[7:] = np.nan
        self.pose.apply_motor_monitor_pose(self.m, self.d, self.sign, raw)
        q = vector(self.d.qpos[7:].copy(), 30)
        if np.any(q < self.m.jnt_range[1:, 0] - 0.005) or np.any(
            q > self.m.jnt_range[1:, 1] + 0.005
        ):
            raise ValueError("joint range")
        reverse = self.forward(q)
        if max(abs(reverse[k] - raw[k]) for k in self.names) > 0.1:
            raise ValueError("R5 round-trip error")
        return q, raw

    def blocks(self, q, active=None):
        # Use the same Pilot forward maps and ordering as decode. Diagnostic only:
        # some upstream functions round to .01 mm. Reject singular/saturated maps.
        for side in ("left", "right"):
            for suffixes in [
                ("hip_pitch",),
                ("knee_pitch",),
                ("elbow_pitch",),
                ("ankle_pitch", "ankle_roll"),
                ("wrist_pitch", "wrist_yaw"),
            ]:
                names = [side + "_" + k for k in suffixes]
                ids = [BODY30.index(k) for k in names]
                if active is not None and ids[0] not in active:
                    continue
                motors = [self.pose.mujoco_joint_to_motor(k) for k in names]

                def lengths(v, motors=motors):
                    values = self.forward(v)
                    return np.array([values[k] for k in motors]) * 1e-3

                h = 0.004
                kind = {
                    "hip_pitch": "THIGH",
                    "knee_pitch": "KNEE",
                    "elbow_pitch": "ELBOW",
                    "ankle_pitch": "ANKLE",
                    "wrist_pitch": "WRIST",
                }[suffixes[0]]
                lo, hi = (
                    getattr(self.linear, kind + "_LENGTH_" + s) for s in ("MIN", "MAX")
                )
                cols = []
                for i in ids:
                    delta = np.zeros(30)
                    delta[i] = h
                    a, b = lengths(q + delta), lengths(q - delta)
                    # Central differences through clamped lengths are not a valid Jacobian.
                    if np.any(np.minimum(a, b) * 1000 <= lo + 0.01) or np.any(
                        np.maximum(a, b) * 1000 >= hi - 0.01
                    ):
                        raise ValueError("rod travel boundary: " + str(names))
                    cols.append((a - b) / (2 * h))
                jac = np.stack(cols, axis=1)
                if (
                    np.linalg.svd(jac, compute_uv=False).min() < 0.001
                    or np.linalg.cond(jac) > 100
                ):
                    raise ValueError("singular/clipped transmission: " + str(names))
                yield names, ids, motors, jac


def audit(pilot):
    from .asset import REST

    mapping = PilotMapping(pilot)
    rng = np.random.default_rng(1213)
    power = []
    errors = []
    bad = []
    for _ in range(32):
        q = REST.copy() + rng.uniform(-0.04, 0.04, 30)
        q = np.clip(
            q, mapping.m.jnt_range[1:, 0] + 0.01, mapping.m.jnt_range[1:, 1] - 0.01
        )
        raw = mapping.forward(q)
        groups = ("head", "waist", "left_arm", "right_arm", "left_leg", "right_leg")
        row = dict(
            zip(
                groups,
                np.split([raw[n] for n in mapping.names], [2, 4, 11, 18, 24]),
                strict=True,
            ),
            pos_frame="r5",
        )
        try:
            recovered, _ = mapping.decode(row)
            errors.append(float(max(abs(recovered - q))))
            for _names, ids, _motors, jac in mapping.blocks(q):
                dq = rng.normal(size=len(ids))
                tau = rng.normal(size=len(ids))
                force = np.linalg.solve(jac.T, tau)
                speed = jac @ dq
                power.append(float(abs(tau @ dq - force @ speed)))
        except (ValueError, ArithmeticError) as exc:
            bad.append(str(exc))
    print(
        dict(
            samples=32,
            rejected=len(bad),
            first_error=bad[:2],
            round_trip_max_rad=max(errors, default=None),
            power_checks=len(power),
            max_power_residual=max(power, default=None),
        )
    )
    if bad or len(power) != 320 or max(errors) > 0.005:
        raise ValueError("conversion audit failed")


if __name__ == "__main__":
    audit(sys.argv[1])
