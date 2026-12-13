"""SOMA Uniform BVH：内禀 ZYX，位置通道替换 offset，厘米 Y-up → 米 Z-up。"""

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from .motion import FPS


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def skeleton(path):
    header, body = Path(path).read_text().split("MOTION", 1)
    lines = body.strip().split("\n", 2)
    frames = int(lines[0].split(":")[1])
    dt = float(lines[1].split(":")[1])
    if abs(dt - 1 / 120) > 1e-6 or frames < 8:
        raise ValueError("source clock/length")
    stack = []
    nodes = []
    col = 0
    for line in header.splitlines():
        a = line.split()
        if not a:
            continue
        if a[0] in ("ROOT", "JOINT", "End"):
            name = a[1]
        elif a[0] == "{":
            stack.append(name)
        elif a[0] == "}":
            stack.pop()
        elif a[0] == "OFFSET":
            offset = np.array(a[1:], float) * 0.01
        elif a[0] == "CHANNELS":
            width = int(a[1])
            order = [
                "Xposition",
                "Yposition",
                "Zposition",
                "Zrotation",
                "Yrotation",
                "Xrotation",
            ]
            if width not in (3, 6) or a[2:] != order[-width:]:
                raise ValueError("source channel order")
            nodes.append(
                (name, stack[-2] if len(stack) > 1 else None, offset, col, width)
            )
            col += width
    x = np.fromstring(lines[2], sep=" ").reshape(frames, col)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite source")
    times = np.arange((frames - 1) * FPS // 120 + 1) * 120 / FPS
    # Work at source rate for global FK, low-pass landmarks before downsampling.
    rot = {None: np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)}
    pos = {None: np.zeros(3)}
    for name, parent, offset, start, width in nodes:
        if any(
            t in name for t in ("Thumb", "Pinky", "Ring", "Middle", "Index")
        ) and not name.endswith("Middle1"):
            continue
        local = x[:, start : start + 3] * 0.01 if width == 6 else offset
        pos[name] = pos[parent] + np.einsum("...ij,...j->...i", rot[parent], local)
        rot[name] = (
            rot[parent]
            @ Rotation.from_euler(
                "ZYX", x[:, start + width - 3 : start + width], degrees=True
            ).as_matrix()
        )
    lo = times.astype(int)
    f = (times - lo)[:, None]

    def down(y):
        z = gaussian_filter1d(y, 1.25, axis=0, mode="nearest")
        return z[lo] * (1 - f) + z[np.minimum(lo + 1, frames - 1)] * f

    return {k: down(y) for k, y in pos.items() if k is not None}


def frame(left, up):
    z = unit(up)
    x = unit(np.cross(left, z))
    y = np.cross(z, x)
    return np.stack((x, y, z), axis=-1)


def targets(p):
    from .asset import SIDES

    # Human pelvis is at the hip midpoint. K2 Body sits 127 mm above hip pitch.
    pelvis = (p["LeftLeg"] + p["RightLeg"]) / 2
    root = frame(p["LeftLeg"] - p["RightLeg"], p["Chest"] - pelvis)
    chest = frame(p["LeftArm"] - p["RightArm"], p["Neck1"] - p["Chest"])
    root = Rotation.from_matrix(root).as_matrix()
    origin = pelvis.copy()
    origin[:, :2] -= pelvis[0, :2]
    foot = np.stack([p[s + "Foot"] for s in ("Left", "Right")], axis=1)
    ground = np.percentile(foot[:, :, 2], 3)
    leglen = sum(
        np.linalg.norm(p["Left" + a] - p["Left" + b], axis=-1).mean()
        for a, b in [("Leg", "Shin"), ("Shin", "Foot")]
    )
    scale = 0.77 / leglen
    origin[:, :2] *= scale
    origin[:, 2] = (pelvis[:, 2] - ground) * scale + 0.084
    origin += 0.127 * root[:, :, 2]
    target = {
        "waist_yaw": (chest[:, :, 0], chest[:, :, 2]),
        "head_pitch": (unit((p["LeftEye"] + p["RightEye"]) / 2 - p["Head"]), None),
    }
    for side in SIDES:
        s = side.title()
        sg = 1 if side == "left" else -1
        hip = origin + sg * 0.1175 * root[:, :, 1] - 0.127 * root[:, :, 2]
        knee = hip + 0.385 * unit(p[s + "Shin"] - p[s + "Leg"])
        ankle = knee + 0.385 * unit(p[s + "Foot"] - p[s + "Shin"])
        toe = unit(p[s + "ToeBase"] - p[s + "Foot"])
        speed = np.linalg.norm(np.gradient(p[s + "Foot"], axis=0) * FPS, axis=1)
        contact = (speed < 0.15) & (p[s + "Foot"][:, 2] < ground + 0.05)
        edges = np.flatnonzero(np.diff(np.r_[False, contact, False].astype(int)))
        for a, b in edges.reshape(-1, 2):
            if b - a < 3:
                contact[a:b] = False
                continue
            ankle[a:b, :2] = np.median(ankle[a:b, :2], axis=0)
            ankle[a:b, 2] = 0.084
        ankle[:, 2] = np.maximum(ankle[:, 2], 0.083)
        pitch = np.arcsin(np.clip(toe[:, 2], -0.99, 0.99)) + 0.37
        pitch[contact] = 0
        forward = unit(toe * np.array([1, 1, 0])) * np.cos(pitch[:, None])
        forward[:, 2] = np.sin(pitch)
        target[side] = dict(
            knee=knee,
            ankle=gaussian_filter1d(ankle, 1, axis=0),
            foot=forward,
            contact=contact,
            upper=unit(p[s + "ForeArm"] - p[s + "Arm"]),
            lower=unit(p[s + "Hand"] - p[s + "ForeArm"]),
            hand=unit(p[s + "HandMiddle1"] - p[s + "Hand"]),
        )
    return origin, root, target
