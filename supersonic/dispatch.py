"""Offline MotorApi boundary audit. Does not import or link a bus driver."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .asset import BODY30
from .control import BODY, GROUP_IDX, HEAD, bundle, vector
from .shadow import load_npz
from .transmission import PilotMapping


class Routing:
    """Two distinct hypotheses, neither is a motor command.

    `joint` holds measured posture and limited joint effort. `rod` holds
    conjugate SI forces, before drive polarity. Never add the two together.
    """

    def __init__(self, mapping, drives):
        self.mapping = mapping
        self.drives = drives
        self.bounds = mapping.m.jnt_range[1:]
        self.signs = np.array([mapping.sign[n] for n in BODY30])
        # Pilot wrist pitch -> geometry, NOT a confirmed MotorApi convention.
        self.signs[[21, 28]] *= mapping.linear.WRIST_PITCH_JOINT_SIGN

    def inspect(self, q, dq, proposal):
        q, dq = vector(q, 30), vector(dq, 30)
        target = vector(proposal["target"], 30)
        if not np.allclose(
            target, self.drives.target(proposal["action"]), rtol=0, atol=1e-7
        ):
            raise ValueError("scale or zero offset")
        _, tau = self.drives.pd(target, q, dq)
        if not np.allclose(
            tau[BODY], vector(proposal["pd_limited"], 28), rtol=0, atol=1e-6
        ):
            raise ValueError("PD mismatch")
        groups = proposal["groups_nm"]
        if set(groups) not in ({"arm"}, {"leg"}, set(GROUP_IDX)):
            raise ValueError("stage")
        head = proposal["head_rad"]
        if (head is not None) != ("arm" in groups) or (
            head is not None
            and not np.allclose(vector(head, 2), target[HEAD], rtol=0, atol=1e-7)
        ):
            raise ValueError("head route")
        joint = {}
        for k in groups:
            ids = GROUP_IDX[k]
            if not np.allclose(
                tau[ids], vector(groups[k], len(ids)), rtol=0, atol=1e-6
            ):
                raise ValueError("group order")
            joint[k] = dict(
                names=[BODY30[i] for i in ids],
                mode=10,
                measured_rad=(self.signs[ids] * q[ids]).tolist(),
                velocity_rad_s=(self.signs[ids] * dq[ids]).tolist(),
                effort_nm=(self.signs[ids] * tau[ids]).tolist(),
            )
        reasons = ["unverified_sdk_and_polarity", "no_owner_or_site_release"]
        active = np.concatenate(
            [GROUP_IDX[k] for k in groups] + ([HEAD] if head is not None else [])
        )

        def outside(x):
            return np.flatnonzero((x < self.bounds[:, 0]) | (x > self.bounds[:, 1]))

        if len(outside(q)):
            reasons.append("measured_range")
        if np.intersect1d(outside(target), active).size:
            reasons.append("virtual_target_range")
        if np.any(abs(dq[active]) > self.drives.speed[active]):
            reasons.append("nominal_speed")
        rods = {}
        for _, ids, motors, j in self.mapping.blocks(q, active):
            force = np.linalg.solve(j.T, tau[ids])
            speed = j @ dq[ids]
            if (
                not np.all(np.isfinite(force))
                or abs(tau[ids] @ dq[ids] - force @ speed) > 1e-7
            ):
                raise ValueError("power")
            for n, f, v in zip(motors, force, speed, strict=True):
                # Screening references ONLY: kepler_tcp legAliasMaxTorque and
                # SDK arm_max_torque_limit, not continuous or approved ratings.
                limit = (
                    300
                    if "wrist" in n
                    else 3000
                    if "elbow" in n
                    else 4500
                    if "ankle" in n
                    else 8000
                )
                if abs(f) > limit:
                    raise ValueError("rod screening limit: " + n)
                rods[n] = dict(conjugate_N=float(f), speed_m_s=float(v))
        # SDK actuator slots 5,6 are L6,L7. Pilot monitor columns are L7,L6.
        order = [
            f"{s}_{k}"
            for s in ("l", "r")
            for k in ("elbow", "wrist_roll", "wrist_pitch")
        ]
        return dict(
            writable=False,
            blocked=reasons,
            joint=joint,
            rod=rods,
            arm_rod_slots=[rods[n]["conjugate_N"] for n in order]
            if "arm" in groups
            else None,
            head_yaw_pitch_deg=np.rad2deg(target[HEAD] * self.signs[HEAD]).tolist()
            if head is not None
            else None,
            finger_control=None,
        )


def audit(folder, pilot, case):
    m, drives, _ = bundle(folder)
    trace = load_npz(folder, m, case + ".trace.npz")
    routing = Routing(PilotMapping(pilot), drives)
    rejected = Counter()
    flags = Counter()
    peak = {}
    n = len(trace["action"])
    for i in range(n):
        tau = trace["limited"][i]
        target = trace["target"][i]
        proposal = dict(
            action=trace["action"][i],
            target=target,
            pd_limited=tau[BODY],
            groups_nm={k: tau[ids] for k, ids in GROUP_IDX.items()},
            head_rad=target[HEAD],
        )
        try:
            result = routing.inspect(
                trace["qpos"][i, 7:], trace["qvel"][i, 6:], proposal
            )
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            rejected[str(exc)] += 1
            continue
        flags.update(result["blocked"])
        for name, values in result["rod"].items():
            peak[name] = max(peak.get(name, 0), abs(values["conjugate_N"]))
    print(
        json.dumps(
            dict(
                case=case,
                ticks=n,
                conversion_errors=rejected,
                flags=flags,
                peak_conjugate_N=peak,
                writable=False,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("pilot", type=Path)
    p.add_argument(
        "cases",
        nargs="+",
        choices=[
            "hold",
            "arm_probe",
            "standwalk",
            "standing",
            "reach",
            "walk",
            "down_fail",
        ],
    )
    args = p.parse_args()
    for case in args.cases:
        audit(args.folder, args.pilot, case)
