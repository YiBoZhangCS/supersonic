"""仿真 nominal 先验，公式与不确定性见 docs/执行器.md。"""

import json
from math import pi
import numpy as np
import mujoco as mj
from .asset import BODY30, REST, SHA


# kind: 等效减速比、额定 rpm、额定/峰值轴矩、转子惯量先验、带宽 Hz
# 直线轴用行程/角范围的平均雅可比估算；耦合按单杆保守等效。
def screw(stroke, deg, lead):
    return 360 * stroke / (deg * lead)


SPEC = {
    "hip_roll": (100, 2000, 1, 2.5, 5e-6, 0),
    "hip_yaw": (80, 2000, 1, 2.5, 5e-6, 0),
    "hip_pitch": (screw(72, 108.8, 4.5), 2000, 2.5, 7.5, 1.2e-5, 0),
    "knee_pitch": (screw(80, 122, 4.5), 2000, 2.5, 7.5, 1.2e-5, 0),
    "ankle_pitch": (screw(89, 80, 4.5), 2000, 1.5, 4.5, 7.5e-6, 0),
    "ankle_roll": (screw(89, 50, 6.51), 2000, 1.5, 4.5, 7.5e-6, 0),
    "waist_roll": (100, 2000, 1, 2.5, 5e-6, 5),
    "waist_yaw": (80, 2000, 1, 2.5, 5e-6, 5),
    "head_yaw": (100, 2000, 0.1, 0.3, 5e-7, 6),
    "head_pitch": (100, 2000, 0.1, 0.3, 5e-7, 6),
    "shoulder_pitch": (80, 2000, 1, 2.5, 5e-6, 4.5),
    "shoulder_roll": (80, 2000, 1, 2.5, 5e-6, 4.5),
    "shoulder_yaw": (100, 2000, 1, 2.5, 5e-6, 5.5),
    "elbow_pitch": (screw(50, 128, 4.5), 2000, 1, 2.5, 5e-6, 5.5),
    "elbow_yaw": (80, 2000, 0.2, 0.6, 1e-6, 6),
    "wrist_pitch": (screw(40, 130, 2.1), 3000, 0.2, 0.6, 1e-6, 7),
    "wrist_yaw": (screw(40, 60, 2.1), 3000, 0.2, 0.6, 1e-6, 7),
}
LEG_PD = dict(
    hip_roll=(400, 30),
    hip_yaw=(150, 30),
    hip_pitch=(200, 15),
    knee_pitch=(300, 30),
    ankle_pitch=(60, 10),
    ankle_roll=(60, 10),
)


def profile(m, calibration=None):
    if calibration is not None:
        config = json.loads(calibration.read_text())
        if (
            config["asset_sha256"] != SHA
            or not config["evidence"]
            or set(config["joints"]) != set(BODY30)
        ):
            raise ValueError("incomplete calibration")
        table = {n: config["joints"][n] for n in BODY30}
    else:
        groups = [n.removeprefix("left_").removeprefix("right_") for n in BODY30]
        arm = np.array([SPEC[g][4] * SPEC[g][0] ** 2 for g in groups])
        m.dof_armature[6:] = arm
        d = mj.MjData(m)
        d.qpos[7:] = REST
        mj.mj_forward(m, d)
        M = np.empty((m.nv, m.nv))
        if int(mj.__version__.split(".")[0]) >= 4:
            mj.mj_fullM(m, d, M)
        else:
            mj.mj_fullM(m, M, d.qM)
        inertia = 1 / np.diag(np.linalg.inv(M))[6:]
        table = {}
        for i, (n, g) in enumerate(zip(BODY30, groups, strict=True)):
            ratio, rpm, rated, peak, _, hz = SPEC[g]
            effort = (
                min(0.75 * ratio * peak, 130) if g in LEG_PD else 0.8 * ratio * rated
            )
            stall = max(effort, 0.8 * ratio * peak)
            velocity = rpm * pi / 30 / ratio / (1 - rated / peak)
            kp, kd = LEG_PD.get(
                g,
                (inertia[i] * (2 * pi * hz) ** 2, 2 * 1.05 * inertia[i] * 2 * pi * hz),
            )
            table[n] = dict(
                kp=float(kp),
                kd=float(kd),
                effort=effort,
                stall=stall,
                velocity=velocity,
                armature=float(arm[i]),
                scale=min(0.25 * effort / kp, 0.5 * np.ptp(m.joint(n).range)),
                effective_inertia=float(inertia[i]),
                ratio=ratio,
            )
    for n, j in table.items():
        if (
            not all(
                np.isfinite(j[k]) and j[k] > 0
                for k in (
                    "kp",
                    "kd",
                    "effort",
                    "velocity",
                    "armature",
                    "scale",
                    "stall",
                )
            )
            or j["stall"] < j["effort"]
        ):
            raise ValueError(n)
    return table
