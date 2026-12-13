"""Batched damped least-squares IK with joint limits and stance correction."""

import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from .asset import BODY30, REST, SIDES, xml
from .soma import skeleton, targets
from .motion import clip, FPS


def rotate(r, x):
    return np.einsum("...ij,...j->...i", r, x)


def tree(m):
    cols = {m.body(n).id: i for i, n in enumerate(BODY30)}
    return [
        (
            cols.get(m.body(n).parentid[0], -1),
            m.body(n).pos.copy(),
            m.joint(n).axis.copy(),
        )
        for n in BODY30
    ]


def fk(spec, base, root, q):
    axes = np.stack([j[2] for j in spec])
    local = (
        Rotation.from_rotvec((q[:, :, None] * axes).reshape(-1, 3))
        .as_matrix()
        .reshape(len(q), 30, 3, 3)
    )
    pos = {-1: base}
    rot = {-1: root}
    world = []
    for i, (parent, offset, axis) in enumerate(spec):
        pos[i] = pos[parent] + rotate(rot[parent], offset)
        rot[i] = rot[parent] @ local[:, i]
        world.append(rotate(rot[parent], axis))
    return pos, rot, np.stack(world, axis=1)


def solve(m, p):
    base, root, t = targets(p)
    n = len(base)
    spec = tree(m)
    q = np.tile(REST, (n, 1))
    # Start from limb directions to avoid the straight-elbow branch and shoulder flips.
    for k, side in enumerate(SIDES):
        j = 16 + k * 7
        upper = rotate(root.transpose(0, 2, 1), t[side]["upper"])
        lower = rotate(root.transpose(0, 2, 1), t[side]["lower"])
        sign = 1 - 2 * k
        pitch = np.arctan2(upper[:, 0], -upper[:, 2])
        q[:, j] = np.where(pitch < -1.58, pitch + 2 * np.pi, pitch)
        q[:, j + 1] = np.arcsin(np.clip(sign * upper[:, 1], 0.02, 0.99))
        q[:, j + 3] = np.arccos(np.clip((upper * lower).sum(1), -0.99, 0.999))
    lo, hi = m.jnt_range[1:].T
    q = np.clip(q, lo, hi)
    _, initial, _ = fk(spec, base, root, q)
    for k, side in enumerate(SIDES):
        j = 16 + k * 7
        lower = rotate(initial[j + 1].transpose(0, 2, 1), t[side]["lower"])
        q[:, j + 2] = np.clip(
            np.arctan2((1 - 2 * k) * lower[:, 1], lower[:, 0]), -1.5, 1.5
        )
    q = gaussian_filter1d(q, 2, axis=0)
    for it in range(13):
        pos, rot, axes = fk(spec, base, root, q)

        def fit(start, end, goals):
            residual = []
            jac = []
            for body, goal, weight, direction in goals:
                current = (
                    pos[body] if direction is None else rotate(rot[body], direction)
                )
                residual.append((goal - current) * weight)
                diff = current[:, None, :]
                if direction is None:
                    diff = diff - np.stack([pos[j] for j in range(start, end)], axis=1)
                J = np.cross(axes[:, start:end], diff)
                J[:, body + 1 - start :] = 0
                jac.append(J * weight)
            J = np.concatenate(jac, axis=2)
            e = np.concatenate(residual, axis=1)
            current = q[:, start:end]
            H = J @ J.transpose(0, 2, 1) + np.eye(end - start) * 0.003
            rhs = rotate(J, e) + 0.0006 * (REST[start:end] - current)
            delta = np.linalg.solve(H, rhs[..., None])[..., 0]
            q[:, start:end] = np.clip(
                current + np.clip(delta, -0.28, 0.28), lo[start:end], hi[start:end]
            )

        fit(
            12,
            16,
            [
                (13, t["waist_yaw"][0], 0.45, [1, 0, 0]),
                (13, t["waist_yaw"][1], 0.35, [0, 0, 1]),
                (15, t["head_pitch"][0], 0.14, [1, 0, 0]),
            ],
        )
        for k, s in enumerate(SIDES):
            a = t[s]
            i = k * 6
            j = 16 + k * 7
            fit(
                i,
                i + 6,
                [
                    (i + 3, a["knee"], 0.45, None),
                    (i + 4, a["ankle"], 1.8, None),
                    (i + 5, a["foot"], 0.28, [1, 0, 0]),
                    (i + 5, np.broadcast_to([0, 0, 1], (n, 3)), 0.10, [0, 0, 1]),
                ],
            )
            elbow = pos[j + 1] + 0.329 * a["upper"]
            wrist = elbow + 0.246 * a["lower"]
            a["wrist"] = wrist.copy()
            # Keep the fixed thumb clear of the ipsilateral thigh on low arm swings.
            lateral = root[:, :, 1] * (1 if k == 0 else -1)
            inner = np.sum((wrist - base) * lateral, axis=1)
            down = np.clip((base[:, 2] + 0.16 - wrist[:, 2]) / 0.18, 0, 1)
            near = np.clip(
                (0.32 - abs(np.sum((wrist - base) * root[:, :, 0], axis=1))) / 0.15,
                0,
                1,
            )
            wrist = (
                wrist
                + lateral * (np.clip(0.305 - inner, 0, 0.13) * down * near)[:, None]
            )
            fit(
                j,
                j + 7,
                [
                    (j + 3, elbow, 0.78, None),
                    (j + 6, wrist, 1.6, None),
                    (j + 6, a["hand"], 0.14, [0, 0, -1]),
                ],
            )
        if it in (2, 5, 8, 10):
            q = gaussian_filter1d(q, 2, axis=0)
    q = gaussian_filter1d(q, 2.1, axis=0)
    # Resolve arm-to-torso/leg penetrations by the signed-distance Jacobian
    # over the movable arm columns. All checks below use the corrected poses.
    d = mj.MjData(m)
    quat = Rotation.from_matrix(root).as_quat()[:, [3, 0, 1, 2]]
    jac1 = np.empty((3, m.nv))
    jac2 = np.empty_like(jac1)
    for _ in range(3):
        shift = np.zeros_like(q)
        for f in range(n):
            d.qpos[:3] = base[f]
            d.qpos[3:7] = quat[f]
            d.qpos[7:] = q[f]
            mj.mj_fwdPosition(m, d)
            for c in d.contact:
                if 0 in c.geom or c.dist > -0.003:
                    continue
                b1, b2 = m.geom_bodyid[c.geom]
                mj.mj_jac(m, d, jac1, None, c.pos, b1)
                mj.mj_jac(m, d, jac2, None, c.pos, b2)
                grad = c.frame[:3] @ (jac2[:, 22:] - jac1[:, 22:])
                shift[f, 16:] += grad * ((0.004 - c.dist) / (grad @ grad + 0.002))
        if not np.any(shift):
            break
        q = np.clip(
            q + gaussian_filter1d(np.clip(shift, -0.13, 0.13), 1.8, axis=0), lo, hi
        )
    pos, rot, _ = fk(spec, base, root, q)
    # Translate the root by the common residual of planted soles. Blend each
    # stance segment into swing without removing ballistic vertical motion.
    correction = np.zeros((n, 2))
    weight = np.zeros(n)
    for k, s in enumerate(SIDES):
        i = 5 + 6 * k
        center = pos[i] + rotate(rot[i], [0.0425, 0, -0.056])
        edges = np.flatnonzero(
            np.diff(np.r_[False, t[s]["contact"], False].astype(int))
        )
        for start, stop in edges.reshape(-1, 2):
            xy = center[start:stop, :2]
            correction[start:stop] += np.median(xy, axis=0) - xy
            weight[start:stop] += 1
    correction = gaussian_filter1d(
        correction / np.maximum(weight[:, None], 1), 1.4, axis=0
    )
    base[:, :2] += np.clip(correction, -0.08, 0.08)
    pos, rot, _ = fk(spec, base, root, q)
    soles = []
    slip = []
    wrists = []
    for k, s in enumerate(SIDES):
        i = 5 + 6 * k
        points = np.stack([m.geom(f"{s}_foot{j}_collision").pos for j in range(1, 5)])
        world = pos[i][:, None, :] + points @ rot[i].transpose(0, 2, 1)
        soles.append(world[:, :, 2].min(1) - 0.005)
        stance = t[s]["contact"]
        slip.extend(
            np.linalg.norm(np.diff(world[:, :, :2].mean(1), axis=0) * FPS, axis=1)[
                stance[1:] & stance[:-1]
            ]
        )
        wrists.extend(np.linalg.norm(pos[22 + k * 7] - t[s]["wrist"], axis=1))
    low = np.min(soles, axis=0)
    # Preserve flight phases: adjust only penetration or confirmed stance.
    support = t["left"]["contact"] | t["right"]["contact"]
    dz = gaussian_filter1d(np.where(support, -low, np.maximum(-low, 0)), 1.2)
    base[:, 2] += dz
    return clip(base, Rotation.from_matrix(root), q, BODY30), dict(
        slip_p95=float(np.percentile(slip, 95)) if slip else None,
        stance_samples=len(slip),
        wrist_p95=float(np.percentile(wrists, 95)),
        correction_p95=float(np.percentile(abs(dz), 95)),
    )


def longest(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return int(np.max(edges[1::2] - edges[::2], initial=0))


def quality(m, data):
    d = mj.MjData(m)
    low = []
    soles = []
    depth = []
    feet = [m.geom(f"{s}_foot{j}_collision").id for s in SIDES for j in range(1, 5)]
    for xyz, quat, q in zip(
        data["root_pos_w"], data["root_quat_w"], data["joint_pos"], strict=True
    ):
        d.qpos[:3] = xyz
        d.qpos[3:7] = quat
        d.qpos[7:] = q
        mj.mj_fwdPosition(m, d)
        low.append(d.xpos[1:, 2].min())
        soles.append(d.geom_xpos[feet, 2].min() - 0.005)
        depth.append(max((-c.dist for c in d.contact if 0 not in c.geom), default=0.0))
    low = np.array(low)
    soles = np.array(soles)
    depth = np.array(depth)
    upright = 1 - 2 * (data["root_quat_w"][:, 1:3] ** 2).sum(1) > 0.9
    still = np.linalg.norm(data["root_lin_vel_w"], axis=1) < 0.15
    faults = []
    if longest(low > 0.2) >= 30:
        faults.append("elevated")
    if low.min() < -0.12 or np.mean(low < -0.08) > 0.8:
        faults.append("penetration")
    if (
        longest((soles > 0.02) & upright & still & (data["root_pos_w"][:, 2] > 0.84))
        >= 25
    ):
        faults.append("floating")
    if depth.max() > 0.045 or np.mean(depth > 0.015) > 0.10:
        faults.append("self_collision")
    if soles.min() < -0.035:
        faults.append("sole_penetration")
    if np.abs(data["joint_vel"]).max() > 25:
        faults.append("velocity_spike")
    return dict(
        faults=faults,
        depth=float(depth.max()),
        sole_min=float(soles.min()),
        frames=len(low),
    )


def convert(m, path):
    data, stats = solve(m, skeleton(path))
    stats.update(quality(m, data))
    if stats["wrist_p95"] > 0.20:
        stats["faults"].append("wrist_error")
    if (stats["slip_p95"] or 0) > 0.65:
        stats["faults"].append("stance_slip")
    return data, stats


def model(path):
    return mj.MjModel.from_xml_string(xml(path, floor=True))
