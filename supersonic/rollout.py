"""Held-out ONNX → PD → native MuJoCo. Only the reference data gets replayed."""

import argparse
from collections import deque
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
import onnxruntime as ort
from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw, ImageFont
from .asset import BODY30, REST, xml
from .soma import skeleton


def export(path, out):
    import torch
    from supermimic.models import MultiEncoderAE
    from supermimic.tasks.task_spec import resolve_task_specs, TasksCfg
    from supermimic.runners.exporter import _SingleEncoderOnnx, _export_onnx

    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ck["identity"]["cfg"]
    actor = MultiEncoderAE(
        96,
        30,
        resolve_task_specs(TasksCfg(), None, 690, "cpu"),
        cfg["slot_mix"],
        32,
        tuple(cfg["actor_hidden_dims"]),
        cfg["latent_bc_weight"],
        10,
    )
    actor.load_state_dict(ck["actor"])
    actor.eval()
    net = _SingleEncoderOnnx(actor, "motion", [3, 3, 30, 30, 30])
    x = torch.zeros((1, net.input_size))
    _export_onnx(net, (x,), ["input"], ["actions"], str(out))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    return (
        ort.InferenceSession(
            str(out), sess_options=opts, providers=["CPUExecutionProvider"]
        ),
        ck["identity"],
        net,
    )


def predict(session, d, history, motion, t, prev):
    base = Rotation.from_quat(d.qpos[[4, 5, 6, 3]])
    sensor = np.r_[
        base.inv().apply([0.0, 0.0, -1.0]),
        d.qvel[3:6],
        d.qpos[7:] - REST,
        d.qvel[6:],
        prev,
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
    action = session.run(None, {"input": x})[0][0]
    if not np.isfinite(action).all():
        raise RuntimeError("nonfinite action")
    return action, x


def scene(asset, params):
    root = ET.fromstring(xml(asset, visual=True, floor=True))
    act = ET.SubElement(root, "actuator")
    for name in BODY30:
        root.find(f".//joint[@name='{name}']").set(
            "armature", str(params[name]["armature"])
        )
        ET.SubElement(act, "motor", joint=name, name=name)
    root.find("option").attrib.update(iterations="30", ls_iterations="50")
    world = root.find("worldbody")
    world.find("geom").set("rgba", ".18 .22 .27 1")
    ET.SubElement(world, "light", pos="0 -2 5", dir="0 0 -1", directional="true")
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if [m.joint(i).name for i in m.actuator_trnid[:, 0]] != list(BODY30):
        raise ValueError("ordering")
    return m


def set_reference(d, x, t):
    d.qpos[:] = np.r_[x["root_pos_w"][t], x["root_quat_w"][t], x["joint_pos"][t]]


def rollout(m, session, params, x, net, scorer=None):
    import torch

    if scorer is not None:
        scorer.reset()
    d = mj.MjData(m)
    ref = mj.MjData(m)
    set_reference(d, x, 0)
    ori = Rotation.from_quat(d.qpos[[4, 5, 6, 3]])
    d.qvel[:] = np.r_[
        x["root_lin_vel_w"][0],
        ori.inv().apply(x["root_ang_vel_w"][0]),
        x["joint_vel"][0],
    ]
    mj.mj_forward(m, d)
    history = deque(maxlen=10)
    prev = np.zeros(30)
    trace = []
    error = []
    sat = []
    slip = []
    reason = "motion_end"
    max_onnx = 0.0
    kp, kd, cap, stall, speed, scale = [
        np.array([params[n][key] for n in BODY30])
        for key in ["kp", "kd", "effort", "stall", "velocity", "scale"]
    ]
    wrists = [m.body(n + "_wrist_yaw").id for n in ("left", "right")]
    for t in range(len(x["joint_pos"])):
        set_reference(ref, x, t)
        mj.mj_forward(m, ref)
        trace.append(d.qpos.copy())
        error.append(np.linalg.norm(d.xpos[wrists] - ref.xpos[wrists], axis=1))
        if abs(d.qpos[2] - ref.qpos[2]) > 0.25:
            reason = "anchor_height"
            break
        if abs(d.xmat[1, 8] - ref.xmat[1, 8]) > 0.8:
            reason = "anchor_orientation"
            break
        if t == len(x["joint_pos"]) - 1:
            break
        prev, inputs = predict(session, d, history, x, t, prev)
        if t % 10 == 0:
            with torch.no_grad():
                raw = net(torch.from_numpy(inputs)).numpy()[0]
            max_onnx = max(max_onnx, float(np.max(abs(raw - prev))))
            np.testing.assert_allclose(raw, prev, rtol=1e-4, atol=1e-5)
        target = REST + scale * prev
        for _ in range(4):
            vel = d.qvel[6:]
            tau = kp * (target - d.qpos[7:]) - kd * vel
            v = np.clip(vel / speed, -1 - cap / stall, 1 + cap / stall)
            d.ctrl[:] = np.clip(
                tau,
                np.maximum(-cap, stall * (-1 - v)),
                np.minimum(cap, stall * (1 - v)),
            )
            sat.append(np.mean(abs(tau - d.ctrl) > 1e-5))
            mj.mj_step(m, d)
        if scorer is not None:
            scorer.observe(d, prev)
        mj.mj_forward(m, d)
        if not np.isfinite(d.qpos).all() or d.time < (t + 1) * 0.02 - 1e-7:
            raise RuntimeError("simulation reset/nonfinite")
        for c in d.contact:
            if 0 not in c.geom:
                continue
            g = max(c.geom)
            if "_foot" in m.geom(g).name:
                vel = np.empty(6)
                mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_GEOM, g, vel, 0)
                slip.append(np.linalg.norm(vel[3:5]))
    trace = np.array(trace)
    return trace, dict(
        reason=reason,
        frames=len(trace),
        reference_frames=len(x["joint_pos"]),
        wrist_p95_m=float(np.percentile(error, 95)),
        saturated_fraction=float(np.mean(sat)) if sat else None,
        slip_mean_m_s=float(np.mean(slip)) if slip else None,
        onnx_max_abs=max_onnx,
        **(scorer.score(x, trace) if scorer is not None else {}),
    )


def movie(m, x, trace, human, path, step):
    # Offline renderer reads the completed physics trace, never feeds it back into rollout.
    ref = mj.MjData(m)
    actual = mj.MjData(m)
    cam = mj.MjvCamera()
    cam.distance = 3.04
    cam.azimuth = 133
    cam.elevation = -12
    option = mj.MjvOption()
    option.geomgroup[3] = 0
    font = ImageFont.truetype("DejaVuSans.ttf", 15)
    links = [("Hips", "Chest", "Neck1", "Head", "HeadEnd")]
    for side in ("Left", "Right"):
        links.extend(
            [
                ("Hips", side + "Leg", side + "Shin", side + "Foot", side + "ToeBase"),
                ("Neck1", side + "Arm", side + "ForeArm", side + "Hand"),
            ]
        )
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1200x448",
            "-r",
            "50",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        with mj.Renderer(m, height=416, width=400) as renderer:
            for i, q in enumerate(trace):
                actual.qpos[:] = q
                set_reference(ref, x, i)
                canvas = Image.new("RGB", (1200, 448), "#101921")
                draw = ImageDraw.Draw(canvas)
                for j, label in enumerate(
                    [
                        "01   SOMA  /  HUMAN",
                        "02   K2  /  REFERENCE",
                        f"03   POLICY  /  STEP {step:06}",
                    ]
                ):
                    draw.text((j * 400 + 17, 8), label, font=font, fill="#94dace")
                center = human["Hips"][i]
                for chain in links:
                    pts = []
                    for k in chain:
                        v = human[k][i].copy()
                        v[:2] -= center[:2]
                        pts.append(
                            (
                                200 + 143 * (v[0] - v[1]),
                                423 - 198 * v[2] + 20 * (v[0] + v[1]),
                            )
                        )
                    draw.line(pts, fill="#77d5c7", width=5)
                    for u, v in pts:
                        draw.ellipse((u - 4, v - 4, u + 4, v + 4), fill="#e8eee9")
                cam.lookat[:] = [*ref.qpos[:2], 0.88]
                for j, d in enumerate((ref, actual), 1):
                    mj.mj_forward(m, d)
                    renderer.update_scene(d, camera=cam, scene_option=option)
                    canvas.paste(Image.fromarray(renderer.render()), (400 * j, 32))
                proc.stdin.write(canvas.tobytes())
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("video encoding failed")


def evaluate(a):
    import torch

    torch.set_num_threads(2)
    a.out.mkdir(parents=True, exist_ok=False)
    session, identity, net = export(a.checkpoint, a.out / "motion.onnx")
    step = int(a.checkpoint.stem.split("-")[-1])
    params = identity["drives"]
    m = scene(a.asset, params)
    scorer = None
    if a.physical_return:
        from .physical_return import PhysicalReturn

        scorer = PhysicalReturn(a.asset, m)
    with (a.root / "catalog-v2/catalog.jsonl").open() as f:
        catalog = {r["name"]: r for r in map(json.loads, f) if r["status"] == "test"}
    rows = []
    for receipt in sorted((a.root / "ik02/test").glob("*/*.json")):
        row = json.loads(receipt.read_text())
        if row["faults"]:
            continue
        if row["name"] not in catalog:
            raise ValueError("not held out")
        rows.append((row, receipt.with_suffix(".npz")))
    if not a.preview and not (a.root / "ik02/results.jsonl").exists():
        raise ValueError("incomplete test set")
    report = []
    rendered = set()
    for row, path in rows:
        category = row["category"]
        if a.preview and category in rendered:
            continue
        with np.load(path) as clip:
            x = dict(clip)
        if tuple(x["joint_names"]) != BODY30 or x["fps"] != 50:
            raise ValueError("contract")
        trace, stats = rollout(m, session, params, x, net, scorer)
        record = dict(
            **stats,
            category=category,
            key=row["key"],
            step=step,
            source=identity["sha"],
            diagnostic=identity["data"]["diagnostic"],
        )
        if len(rendered) < a.videos and category not in rendered:
            name = row["key"] + ".mp4"
            human = skeleton(a.root / "raw" / catalog[row["name"]]["path"])
            movie(m, x, trace, human, a.out / name, step)
            np.save(a.out / (row["key"] + ".npy"), trace)
            rendered.add(category)
            record["video"] = name
        report.append(record)
        print(record, flush=True)
        if a.preview and len(rendered) >= a.videos:
            break
    tmp = a.out / "report.tmp"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
    tmp.replace(a.out / "report.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["root", "asset", "checkpoint", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("--videos", type=int, default=4)
    p.add_argument("--preview", action="store_true")
    p.add_argument(
        "--physical-return",
        action="store_true",
        help="Score mjlab rewards in the same physics pass",
    )
    evaluate(p.parse_args())
