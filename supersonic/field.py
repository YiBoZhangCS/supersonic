"""Collect detailed physics traces for handoff; never attach to a device."""

import argparse
import json
import shutil
import subprocess
from hashlib import sha256
from pathlib import Path

import numpy as np

from .asset import BODY30
from .control import POLICY_HZ, SERVO_HZ, session_for, validate_motion
from .rapid import validate, validate_report
from .rollout import movie, rollout, scene
from .soma import skeleton

CASES = {
    "standing": "8635c021d3eb8ca67cbdc645",
    "reach": "d1728745b31ea9c383ba24a9",
    "walk": "5f80319466a79d1000bd6167",
    "down_fail": "51a5b3feaa1f8cd56c60f969",
}


def team_reference(x, name):
    """Derived simulation probes, never absolute setpoints for the installed robot."""
    if name not in ("hold", "arm_probe"):
        return x
    length = 751 if name == "hold" else 401
    y = {}
    for k, v in x.items():
        y[k] = v if k in ("fps", "joint_names") else np.repeat(v[60:61], length, axis=0)
        if "vel" in k:
            y[k].fill(0)
    if name == "arm_probe":
        # 1s rest, 2s forward, 2s hold, 2s return, 1s rest, C2 endpoints.
        t = np.arange(length) / POLICY_HZ
        u = np.clip(np.minimum(t - 1, 7 - t) / 2, 0, 1)
        displacement = 0.15 * u**3 * (10 - 15 * u + 6 * u * u)
        speed = 0.15 * 30 * u**2 * (1 - u) ** 2 * np.sign(4 - t) / 2
        for side in ("left", "right"):
            j = BODY30.index(side + "_shoulder_pitch")
            y["joint_pos"][:, j] += displacement
            y["joint_vel"][:, j] = speed
    return y


def run(root, asset, out, rapid_run=None, step=230000, team_only=False):
    if rapid_run is not None:
        if step not in (10000, 20000, 30000, 40000):
            raise ValueError("not a rapid milestone")
        arc = rapid_run
        ev = arc / "evals" / f"{step:06}"
        if (ev / "actor.sha256").read_text().strip() != sha256(
            (arc / f"actor-{step:06}.pt").read_bytes()
        ).hexdigest():
            raise ValueError("actor mismatch")
    else:
        if step != 230000:
            raise ValueError("need --rapid-run")
        ev = root / "evals/formal02-230000"
        arc = root / "archives/k2-nominal-02-230000"
    cfg = json.loads((arc / "config.json").read_text())
    raw = json.loads((ev / "report.json").read_text())
    results = {v["key"]: v for v in raw}
    validate(cfg["data"])
    validate_report(raw, step, cfg["sha"])
    if rapid_run is not None and cfg.get("profile") != "rapid":
        raise ValueError("wrong run")
    out.mkdir(parents=True, exist_ok=False)
    for p in [arc / "config.json", ev / "motion.onnx"]:
        shutil.copyfile(p, out / p.name)
    session = session_for(out / "motion.onnx")
    params = cfg["drives"]
    m = scene(asset, params)
    manifest = dict(
        step=step,
        train_sha=cfg["sha"],
        eval_sha=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        names=BODY30,
        policy_hz=POLICY_HZ,
        servo_hz=SERVO_HZ,
        sha256={},
        cases={},
    )
    cases = [("hold", None), ("arm_probe", None), ("standwalk", None)]
    if not team_only:
        cases.extend(CASES.items())
        with (root / "catalog-v2/catalog.jsonl").open() as f:
            catalog = {
                x["name"]: x for x in map(json.loads, f) if x["status"] == "test"
            }
    for name, key in cases:
        p = (
            root / "ik02/test" / key[:2] / (key + ".npz")
            if key
            else root / "raw/standwalk.npz"
        )
        with np.load(p) as clip:
            x = dict(clip)
        x = team_reference(x, name)
        validate_motion(x)
        np.savez(out / (name + ".npz"), **x)
        samples = []

        def observe(t, sub, d, act, target, tau, limited, samples=samples):
            samples.append(
                (
                    d.qpos.copy(),
                    d.qvel.copy(),
                    act.copy(),
                    target.copy(),
                    tau.copy(),
                    limited.copy(),
                    d.sensordata.copy(),
                    d.actuator_force.copy(),
                )
            )

        trace, stats = rollout(m, session, params, x, None, observer=observe)
        cols = dict(
            zip(
                (
                    "qpos",
                    "qvel",
                    "action",
                    "target",
                    "raw",
                    "limited",
                    "sensors",
                    "prior_force",
                ),
                map(np.stack, zip(*samples, strict=True)),
                strict=True,
            )
        )
        if len(samples) != 4 * (len(trace) - 1):
            raise ValueError("misaligned trace")
        np.savez_compressed(out / (name + ".trace.npz"), **cols, final=trace[-1])
        err = np.linalg.norm(trace[:, :2] - x["root_pos_w"][: len(trace), :2], axis=1)
        stats.update(
            key=key,
            root_xy_p95_m=float(np.percentile(err, 95)),
            root_xy_end_m=float(err[-1]),
            joint_rmse_rad=float(
                np.sqrt(np.mean((trace[:, 7:] - x["joint_pos"][: len(trace)]) ** 2))
            ),
            target_outside_fraction=float(
                np.mean(
                    (cols["target"] < m.jnt_range[1:, 0])
                    | (cols["target"] > m.jnt_range[1:, 1])
                )
            ),
        )
        if key:
            if (
                stats["reason"] != results[key]["reason"]
                or abs(stats["wrist_p95_m"] - results[key]["wrist_p95_m"]) > 1e-6
            ):
                raise ValueError(
                    (
                        "rollout changed",
                        name,
                        stats["wrist_p95_m"],
                        results[key]["wrist_p95_m"],
                    )
                )
            row = json.loads(p.with_suffix(".json").read_text())
            human = skeleton(root / "raw" / catalog[row["name"]]["path"])
            stats["video"] = key + ".mp4"
            movie(m, x, trace, human, out / stats["video"], step)
        manifest["cases"][name] = stats
        print(name, stats, flush=True)
    manifest["sha256"] = {
        p.name: sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()
    }
    tmp = out / "manifest.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, allow_nan=False))
    tmp.rename(out / "manifest.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "asset", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--rapid-run", type=Path)
    p.add_argument("--step", type=int, default=230000)
    p.add_argument("--team-only", action="store_true")
    run(**vars(p.parse_args()))
