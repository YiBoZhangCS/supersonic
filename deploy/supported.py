"""Fixed-base joint probes and offline R5 checks. No SDK or enable."""

import argparse
import gzip
import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

from supersonic.asset import BODY28, BODY30, SHA, xml
from supersonic.control import BODY, DIV, HEAD, Drives, Shadow, bundle, vector
from supersonic.shadow import load_npz
from supersonic.transmission import PilotMapping

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT.parent / "pilot"
ASSET = PILOT / "resources/models/full_body/1230-URDF-version-fixed.xml"
RT = Path.home() / "research/runtime/supersonic"
BUNDLE = RT / "stop230/field/team-230000-v2"
MANIFEST = "c52ce8eca41da5bebcb60494b01911e1589018038c6ab955082fb2f4cdec2fa2"
CONFIG = "6b29ff3f75176670c0f6c1b0d75fd3af54ece2c5f6d1e1ba03ee347188e8f2a9"
ARMS = ("left_arm", "right_arm")
LEGS = ("left_leg", "right_leg")
ALL = ("head", "waist", *ARMS, *LEGS)
STAGES = {"upper": ("head", *ARMS), "lower": LEGS, "whole": ALL}
WIDTH = dict(zip(ALL, (2, 2, 7, 7, 6, 6), strict=True))
# R5 observation order, not Body30. The command head order is reversed.
SLOTS = {
    g: slice(i, i + WIDTH[g]) for g, i in zip(ALL, (0, 2, 4, 11, 18, 24), strict=True)
}
HZ = 50


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"version mismatch: {path}")
    return data


def limits(root, names):
    # Read, do not duplicate, the deployed server's deg/mm limits.
    text = checked(root / "motor_dojo_v2/motor_config.h", CONFIG).decode()
    vals = {
        n: (float(a), float(b), u)
        for n, u, a, b in re.findall(
            r'\{\d+, "(\w+)", "[^"]+", MotorType::\w+, "(deg|mm)", ([-.\d]+), ([-.\d]+),',
            text,
        )
    }
    if set(names) != set(vals) or len(vals) != 30:
        raise ValueError("motor layout")
    return np.array([vals[n][:2] for n in names]), [vals[n][2] for n in names]


def amplitudes(folder, stage):
    """Windowed mean pose differences, not virtual policy targets."""
    m = json.loads(checked(folder / "manifest.json", MANIFEST))
    if tuple(m["names"]) != BODY30 or m["step"] != 230000 or m["servo_hz"] != 200:
        raise ValueError("trace identity")
    delta = np.zeros(30)
    for case, peak, axes in [
        ("arm_probe", 600, [16, 23]),
        ("standwalk", 545, [2, 3, 4, 8, 9, 10, 12, 13, 14, 15]),
    ]:
        if (stage == "upper" and case != "arm_probe") or (
            stage == "lower" and case != "standwalk"
        ):
            continue
        q = load_npz(folder, m, case + ".trace.npz")["qpos"][:, 7:]
        diff = q[peak - 15 : peak + 16].mean(0) - q[185:216].mean(0)
        if case == "standwalk":
            # Symmetric flexion, not a weight transfer or a walking command.
            diff[8:11] = diff[2:5]
            if stage == "lower":
                axes = axes[:6]
        # Pilot rounds rods to .01 mm. The old half-amplitude ankle probe
        # exceeded the .0667 mm R5 step at the archived starting pose.
        delta[axes] = diff[axes] * (0.4 if case == "standwalk" else 0.5)
    return vector(delta, 30)


def pack(v, stage):
    # JSON head command reverses the two measured slots. No fingers, no prime.
    return {
        g: (v[SLOTS[g]][::-1] if g == "head" else v[SLOTS[g]]).tolist()
        for g in STAGES[stage]
    }


def flat(r):
    if r["pos_frame"] != "r5" or r["n_dof"] != 30:
        raise ValueError("need Body30 R5 feedback without hands")
    return np.concatenate([vector(r[g], WIDTH[g]) for g in ALL])


def check_bounds(raw, bounds):
    if (
        not np.isfinite(raw).all()
        or np.any(raw < bounds[:, 0])
        or np.any(raw > bounds[:, 1])
    ):
        raise ValueError("outside motor_config range")


def plan(mapping, r, offsets, bounds, units):
    q0, _ = mapping.decode(r)
    initial = flat(r)
    check_bounds(initial, bounds)
    q = q0 + offsets
    low, high = mapping.m.jnt_range[1:].T
    if np.any(q < low) or np.any(q > high):
        raise ValueError("MJCF joint range")

    def fk(row):
        raw = mapping.forward(row)
        mj.mj_forward(mapping.m, mapping.d)
        if mapping.d.ncon:
            raise ValueError("self contact in supported path")
        return np.array([raw[n] for n in mapping.names])

    raw = np.stack([fk(row) for row in q])
    # Preserve untouched slots bit-for-bit (especially rods and head position).
    raw = initial + (raw - raw[0])
    check_bounds(raw, bounds)
    # One command must fit even the 5ms Ruckig per-step gate at team speed=3.
    step = (
        np.array(
            [
                20 if n == "waist_roll" else 24 if u == "deg" else 40 / 3
                for n, u in zip(mapping.names, units, strict=True)
            ]
        )
        * 0.005
    )
    if np.any(abs(np.diff(raw, axis=0)) > step + 1e-9):
        raise ValueError("R5 slew")
    if (
        not np.allclose(raw[0], raw[-1])
        or not np.any(raw[0] != raw.max(0))
        and not np.any(raw[0] != raw.min(0))
    ):
        raise ValueError("empty or open trajectory")
    return q, raw, step


def reference(path, stage, start, folder=BUNDLE):
    """Files use the team's absolute Body30 format. Mask unselected groups."""
    if path is None:
        t = np.arange(8 * HZ + 1) / HZ
        u = np.clip(np.minimum(t - 1, 7 - t) / 2, 0, 1)
        return start + np.outer(
            u**3 * (10 - 15 * u + 6 * u * u), amplitudes(folder, stage)
        )
    with np.load(path, allow_pickle=False) as f:
        if tuple(f["joint_names"]) != BODY30 or float(f["fps"]) != HZ:
            raise ValueError("expected Body30 at 50 Hz")
        q = np.array(f["joint_pos"], dtype=float)
    if (
        q.ndim != 2
        or q.shape[1] != 30
        or not 2 <= len(q) <= 1501
        or not np.isfinite(q).all()
    ):
        raise ValueError("expected finite [2..1501,30] radians")
    if stage == "upper":
        q[:, :14] = q[0, :14]
    if stage == "lower":
        q[:, 12:] = q[0, 12:]
    return q


def plant(params):
    # A fixture fixes the pelvis, not the trunk. There is no ground reaction.
    root = ET.fromstring(xml(ASSET))
    base = root.find("worldbody/body")
    base.remove(base.find("freejoint"))
    ET.SubElement(
        root,
        "option",
        timestep=".005",
        integrator="implicitfast",
        iterations="30",
        ls_iterations="50",
    )
    act = ET.SubElement(root, "actuator")
    for n in BODY30:
        j = params[n]
        root.find(f".//joint[@name='{n}']").set("armature", str(j["armature"]))
        if n in BODY28:
            ET.SubElement(act, "motor", joint=n, name=n)
        else:
            # Position-servo approximation only. No head torque output to SDK.
            ET.SubElement(
                act,
                "position",
                joint=n,
                name=n,
                kp=str(j["kp"]),
                kv=str(j["kd"]),
                forcerange=f"-{j['effort']} {j['effort']}",
            )
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if m.nq != 30 or tuple(m.joint(i).name for i in m.actuator_trnid[:, 0]) != BODY30:
        raise ValueError("actuator order")
    return m


def simulate(params, targets, q0, dq0):
    """One pre-step feedback record per physics tick, no per-tick state reset."""
    m = plant(params)
    d = mj.MjData(m)
    d.qpos[:] = vector(q0, 30)
    d.qvel[:] = vector(dq0, 30)
    drives = Drives(params)
    for i, target in enumerate(targets):
        target = vector(target, 30)
        check_bounds(target, m.jnt_range)
        q, dq = d.qpos.copy(), d.qvel.copy()
        raw, limited = drives.pd(target, q, dq)
        d.ctrl[BODY] = limited[BODY]
        d.ctrl[HEAD] = target[HEAD]
        mj.mj_step(m, d)
        if not np.isfinite(d.qpos).all() or abs(d.time - (i + 1) * 0.005) > 1e-7:
            raise ValueError("physics reset")
        yield {
            "q": q,
            "dq": dq,
            "p": drives.kp[BODY] * (target - q)[BODY],
            "d": -drives.kd[BODY] * dq[BODY],
            "pd_raw": raw[BODY],
            "pd_limited": limited[BODY],
            "saturation": abs(raw[BODY] - limited[BODY]) > 1e-5,
            "actuator_feedback": d.actuator_force.copy(),
            "imu": d.sensordata.copy(),
            "contacts": int(d.ncon),
        }


def digest(x):
    return hashlib.sha256(np.asarray(x, dtype="<f8").tobytes()).hexdigest()


def run(stage, path, logdir, folder=BUNDLE):
    manifest, drives, session = bundle(folder)
    cfg = json.loads((folder / "config.json").read_text())
    # Freeze excitation and initial pose across rapid rounds.
    baseline = json.loads(checked(BUNDLE / "manifest.json", MANIFEST))
    start = load_npz(BUNDLE, baseline, "hold.trace.npz")["qpos"][0, 7:]
    ref = reference(path, stage, start)
    mapping = PilotMapping(PILOT)
    check_bounds(ref, mapping.m.jnt_range[1:])
    if (abs(np.diff(ref, axis=0)) * HZ > drives.speed).any():
        raise ValueError("reference exceeds nominal velocity")
    for row in ref:
        mapping.d.qpos[7:] = row
        mj.mj_forward(mapping.m, mapping.d)
        if mapping.d.ncon:
            raise ValueError("reference self collision")
    if path is None:
        bounds, units = limits(ROOT.parent / "kepler_tcp", mapping.names)
        raw = mapping.forward(ref[0])
        initial = np.array([raw[n] for n in mapping.names])
        obs = dict(pos_frame="r5", n_dof=30, **{g: initial[SLOTS[g]] for g in ALL})
        plan(mapping, obs, ref - ref[0], bounds, units)
    motion = {
        "joint_names": BODY30,
        "fps": HZ,
        "joint_pos": ref,
        "joint_vel": np.gradient(ref, 1 / HZ, axis=0),
        "root_quat_w": np.tile([1.0, 0, 0, 0], (len(ref), 1)),
    }
    shadow = Shadow(session, drives, motion, "full" if stage == "whole" else stage)
    targets = np.repeat(ref[:-1], DIV, axis=0)
    logdir.mkdir(parents=True, exist_ok=True)
    out = logdir / f"{time.time_ns()}-sim-{stage}.jsonl.gz"
    partial = out.with_name(out.name + ".partial")
    h = {
        "kind": "header",
        "schema": "fixture-v1",
        "mode": "sim",
        "enabled": False,
        "stage": stage,
        "engine": mj.__version__,
        "step": manifest["step"],
        "train_sha": manifest["train_sha"],
        "model": manifest["sha256"]["motion.onnx"],
        "config": manifest["sha256"]["config.json"],
        "asset": SHA,
        "reference": digest(targets),
        "source": path.name if path else "preset",
        "body30": BODY30,
        "body28": BODY28,
        "policy_hz": HZ,
        "servo_hz": 200,
        "physics_hz": 200,
        "frames": len(ref) - 1,
        "clock": "sim_ns",
        "units": "rad rad/s Nm",
        "imu_order": "gyro velocity acceleration SI",
        "action_source": "onnx_shadow_only",
        "target_source": "direct_reference",
        "head": "position",
        "fingers": "fixed",
        "fixture": "pelvis_fixed_no_ground",
        "feedback_kind": "simulation_actuator_force_body30",
        "groups": STAGES[stage],
    }
    with gzip.open(partial, "xt", compresslevel=1) as f:

        def emit(row):
            f.write(
                json.dumps(
                    row,
                    allow_nan=False,
                    default=lambda x: x.tolist(),
                    separators=(",", ":"),
                )
                + "\n"
            )

        emit(h)
        for i, x in enumerate(simulate(cfg["drives"], targets, ref[0], np.zeros(30))):
            proposal = shadow.update(
                x["q"], x["dq"], motion["root_quat_w"][i // DIV], x["imu"][:3]
            )
            emit(
                dict(
                    kind="sample",
                    tick=i,
                    frame=i // DIV,
                    source_ns=i * 5000000,
                    period_ns=5000000,
                    mono_ns=time.monotonic_ns(),
                    wall_ns=time.time_ns(),
                    reference_q=targets[i],
                    actual_target=targets[i],
                    reference_dq=motion["joint_vel"][i // DIV],
                    action=proposal["action"],
                    shadow_target=proposal["target"],
                    actual_action=None,
                    head_rad=targets[i, HEAD],
                    **x,
                )
            )
        emit({"kind": "end", "samples": len(targets), "reason": "complete"})
    partial.rename(out)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--file", type=Path)
    p.add_argument("--bundle", type=Path, default=BUNDLE)
    p.add_argument("--logs", type=Path, default=RT / "logs")
    p.add_argument(
        "--site-confirmed",
        action="store_true",
        help="site leg owner only, requires reviewed release",
    )
    args = p.parse_args()
    if args.site_confirmed:
        if args.bundle != BUNDLE:
            p.error("offline bundles only")
        from deploy.leg_stream import onsite

        return onsite(args.stage, args.file, args.logs)
    print(run(args.stage, args.file, args.logs, args.bundle))


if __name__ == "__main__":
    main()
