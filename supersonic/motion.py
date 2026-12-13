"""MotionLoader 格式，位置 m/rad、速度 m/s 或 rad/s，世界系根速度、wxyz。"""

import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp

FPS = 50
FIELDS = (
    "root_pos_w",
    "root_quat_w",
    "root_lin_vel_w",
    "root_ang_vel_w",
    "joint_pos",
    "joint_vel",
)


def clip(pos, rot, q, names):
    if (
        len(pos) < 3
        or q.shape != (len(pos), len(names))
        or len(set(names)) != len(names)
    ):
        raise ValueError("invalid clip layout")
    dq = (rot[1:] * rot[:-1].inv()).as_rotvec() * FPS
    w = np.vstack((dq[0], (dq[:-1] + dq[1:]) / 2, dq[-1]))
    quat = rot.as_quat()[:, [3, 0, 1, 2]]
    quat[1:] *= np.cumprod(np.where((quat[1:] * quat[:-1]).sum(1) < 0, -1, 1))[:, None]
    values = (
        pos,
        quat,
        np.gradient(pos, axis=0) * FPS,
        w,
        q,
        np.gradient(q, axis=0) * FPS,
    )
    result = {
        k: np.asarray(v, dtype=np.float32) for k, v in zip(FIELDS, values, strict=True)
    }
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("nonfinite motion")
    return dict(result, joint_names=np.asarray(names), fps=FPS)


def g1(path):
    import xml.etree.ElementTree as ET
    from mjlab.asset_zoo.robots.unitree_g1 import g1_constants

    base = Path(g1_constants.__file__).parent
    names = [
        j.attrib["name"]
        for j in ET.parse(base / "xmls/g1.xml").findall(".//worldbody//joint[@name]")
    ]
    columns = path.read_text().splitlines()[0].split(",")
    x = np.loadtxt(path, delimiter=",", skiprows=1)
    if len(names) != 29 or not np.all(np.diff(x[:, 0]) == 1):
        raise ValueError("not a continuous G1 CSV")
    t = (x[:, 0] - x[0, 0]) / 120
    u = np.arange(int(t[-1] * FPS) + 1) / FPS
    root = CubicSpline(t, x[:, 1:4] * 0.01)(u)
    rot = Slerp(t, Rotation.from_euler("xyz", x[:, 4:7], degrees=True))(u)
    q = CubicSpline(t, np.deg2rad(x[:, [columns.index(n + "_dof") for n in names]]))(u)
    return clip(root, rot, q, names)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    motion = g1(a.csv)
    np.savez(a.output, **motion)
    print(a.csv, motion["joint_pos"].shape, "@", FPS)
