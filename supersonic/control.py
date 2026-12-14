"""Shared offline inference and joint-space actuation. No device or bus access."""

import json
from collections import deque
from hashlib import sha256
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

from .asset import BODY28, BODY30, REST, SHA

POLICY_HZ, SERVO_HZ = 50, 200
DIV = SERVO_HZ // POLICY_HZ
BODY = np.array([BODY30.index(n) for n in BODY28])
HEAD = np.array([BODY30.index(n) for n in ("head_yaw", "head_pitch")])
# Indexed by the joint-space order in the three MotorApi groups, NOT by R5 aliases.
GROUPS = {"leg": BODY30[:12], "arm": BODY30[16:], "waist": ("waist_yaw", "waist_roll")}
GROUP_IDX = {k: np.array([BODY30.index(n) for n in v]) for k, v in GROUPS.items()}


def vector(x, n):
    a = np.asarray(x, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f"expected finite vector[{n}]")
    return a


def validate_motion(motion):
    if tuple(motion["joint_names"]) != BODY30 or float(motion["fps"]) != POLICY_HZ:
        raise ValueError("Body30 names/order/clock")
    n = len(motion["joint_pos"])
    for k, w in [("joint_pos", 30), ("joint_vel", 30), ("root_quat_w", 4)]:
        x = motion[k]
        if n < 2 or x.shape != (n, w) or not np.isfinite(x).all():
            raise ValueError(k)
    if not np.allclose(np.linalg.norm(motion["root_quat_w"], axis=-1), 1, atol=1e-4):
        raise ValueError("reference wxyz")


def infer(session, history, motion, t, q, dq, quat, gyro, prev):
    if not 0 <= t < len(motion["joint_pos"]):
        raise ValueError("reference exhausted")
    quat = vector(quat, 4)
    if abs(np.linalg.norm(quat) - 1) > 1e-3:
        raise ValueError("IMU wxyz")
    base = Rotation.from_quat(quat[[1, 2, 3, 0]])
    sensor = np.r_[
        base.inv().apply([0.0, 0.0, -1.0]),
        vector(gyro, 3),
        vector(q, 30) - REST,
        vector(dq, 30),
        vector(prev, 30),
    ]
    history.append(sensor)
    while len(history) < 10:
        history.append(sensor)
    idx = np.minimum(t + np.arange(10) * 5, len(motion["joint_pos"]) - 1)
    future = np.c_[motion["joint_pos"][idx], motion["joint_vel"][idx]]
    rel = base.inv() * Rotation.from_quat(motion["root_quat_w"][idx][:, [1, 2, 3, 0]])
    x = np.concatenate(
        [a.ravel() for a in np.split(np.array(history), [3, 6, 36, 66], axis=1)]
        + [future.ravel(), rel.as_matrix()[:, :, :2].ravel()]
    ).astype("f")[None]
    if x.shape != (1, 1620) or not np.isfinite(x).all():
        raise ValueError("invalid policy observation")
    action = session.run(None, {"input": x})[0][0]
    vector(action, 30)
    return action, x


class Drives:
    def __init__(self, params):
        if set(params) != set(BODY30):
            raise ValueError("missing/extra actuator")
        self.kp, self.kd, self.cap, self.stall, self.speed, self.scale = [
            vector([params[n][k] for n in BODY30], 30)
            for k in ("kp", "kd", "effort", "stall", "velocity", "scale")
        ]
        if (
            any((x <= 0).any() for x in vars(self).values())
            or (self.stall < self.cap).any()
        ):
            raise ValueError("invalid drive")

    def target(self, action):
        return REST + self.scale * vector(action, 30)

    def pd(self, target, q, dq):
        raw = self.kp * (target - q) - self.kd * dq
        v = np.clip(
            dq / self.speed, -1 - self.cap / self.stall, 1 + self.cap / self.stall
        )
        limited = np.clip(
            raw,
            np.maximum(-self.cap, self.stall * (-1 - v)),
            np.minimum(self.cap, self.stall * (1 - v)),
        )
        return raw, limited


def session_for(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(
        str(path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    if [(x.name, x.shape) for x in session.get_inputs()] != [
        ("input", [1, 1620])
    ] or session.get_outputs()[0].shape != [1, 30]:
        raise ValueError("ONNX contract")
    return session


def bundle(path):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    for name in ("config.json", "motion.onnx"):
        if sha256((path / name).read_bytes()).hexdigest() != manifest["sha256"][name]:
            raise ValueError("bundle integrity: " + name)
    cfg = json.loads((path / "config.json").read_text())
    if (
        cfg["asset"] != SHA
        or cfg["sha"] != manifest["train_sha"]
        or cfg["data"]["diagnostic"]
        or cfg["cfg"]["history_length"] != 10
        or tuple(manifest["names"]) != BODY30
        or manifest["policy_hz"] != POLICY_HZ
        or manifest["servo_hz"] != SERVO_HZ
    ):
        raise ValueError("incompatible bundle")
    return manifest, Drives(cfg["drives"]), session_for(path / "motion.onnx")


class Shadow:
    """Outputs are proposals, never actuation. Previous action is explicitly sourced."""

    def __init__(self, session, drives, motion, stage):
        validate_motion(motion)
        self.session, self.drives, self.motion = session, drives, motion
        self.history = deque(maxlen=10)
        self.prev = np.zeros(30)
        self.tick = 0
        self.groups = {"upper": ("arm",), "lower": ("leg",), "full": tuple(GROUPS)}[
            stage
        ]
        self.stage = stage

    def update(self, q, dq, quat, gyro, applied_prev=None, fingers=None):
        q, dq = vector(q, 30), vector(dq, 30)
        frame = self.tick // DIV
        if self.tick % DIV == 0:
            self.prev, _ = infer(
                self.session,
                self.history,
                self.motion,
                frame,
                q,
                dq,
                quat,
                gyro,
                self.prev if applied_prev is None else applied_prev,
            )
            self.target = self.drives.target(self.prev)
        raw, limited = self.drives.pd(self.target, q, dq)
        if not np.isfinite(limited).all():
            raise ValueError("non-finite proposal")
        self.tick += 1
        return dict(
            frame=frame,
            action=self.prev.tolist(),
            target=self.target.tolist(),
            pd_raw=raw[BODY].tolist(),
            pd_limited=limited[BODY].tolist(),
            saturation=(abs(raw[BODY] - limited[BODY]) > 1e-5).tolist(),
            groups_nm={k: limited[GROUP_IDX[k]].tolist() for k in self.groups},
            head_rad=self.target[HEAD].tolist() if self.stage != "lower" else None,
            finger_bypass=None if fingers is None else vector(fingers, 12).tolist(),
        )
