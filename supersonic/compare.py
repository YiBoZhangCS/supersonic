"""Replay recorded *applied* Body30 targets in isolated physics, never on hardware."""

import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path

import mujoco as mj
import numpy as np

from .asset import BODY28, BODY30, REST, SHA
from .control import BODY, Drives, vector


def load(path, cfg_path):
    if not path.name.endswith(".jsonl.gz"):
        raise ValueError("incomplete path")
    cfg = cfg_path.read_bytes()
    with gzip.open(path, "rt") as f:
        h = json.loads(next(f))
        if (
            h["kind"] != "header"
            or h["schema"] != 1
            or h["mode"] not in ("replay", "executed")
            or h["servo_hz"] != 200
            or h["policy_hz"] != 50
            or tuple(h["body30"]) != BODY30
            or tuple(h["body28"]) != BODY28
            or h["config"] != hashlib.sha256(cfg).hexdigest()
            or not re.fullmatch("[a-f0-9]{64}", h["model"])
            or not re.fullmatch("[a-f0-9]{64}", h["reference"])
        ):
            raise ValueError(
                "need matching 200 Hz applied targets; passive shadow is not execution"
            )
        real = h["mode"] == "executed"
        if h["enabled"] is not real or (
            real
            and (
                h["stage"] != "full"
                or not h.get("owner_run_id")
                or not re.fullmatch("[a-f0-9]{64}", h.get("sdk_sha256", ""))
                or h.get("feedback_units") != "Body28 joint Nm"
                or h.get("feedback_source") != "measured"
                or h.get("clock") != "monotonic_ns"
            )
        ):
            raise ValueError("missing execution/feedback provenance")
        rows = []
        for line in f:
            x = json.loads(line)
            if x["kind"] == "end":
                break
            i = len(rows)
            if (
                x["kind"] != "sample"
                or x["tick"] != i
                or x["frame"] != i // 4
                or (i and x["seq"] != rows[-1]["seq"] + 1)
            ):
                raise ValueError("discontinuous servo stream")
            if real and (
                x.get("applied_seq") != x["seq"] or x.get("fault") is not False
            ):
                raise ValueError("unconfirmed applied action or fault")
            rows.append(x)
        if not rows or x["kind"] != "end" or x["samples"] != len(rows) or f.read():
            raise ValueError("incomplete stream")
    if len(rows) < 2:
        raise ValueError("insufficient transitions")
    ns = np.array([r["source_ns"] for r in rows], dtype=np.int64)
    if np.max(np.abs(ns - ns[0] - np.arange(len(ns)) * 5000000)) > (
        1000000 if real else 0
    ):
        raise ValueError("clock jitter/drift > 1ms: no resampling or interpolation")
    data = {}
    for k, w in [
        ("actual_target", 30),
        ("actual_action", 30),
        ("q", 30),
        ("dq", 30),
        ("quat", 4),
        ("gyro", 3),
        ("reference_q", 30),
        ("applied_tau", 28 if real else 30),
        ("actuator_feedback", 28 if real else 30),
        ("saturation", 28),
    ]:
        a = np.asarray([r[k] for r in rows], dtype=float)
        if a.shape != (len(rows), w) or not np.isfinite(a).all():
            raise ValueError("invalid " + k)
        data[k] = a
    for k in ("root_pos_w", "root_lin_vel_w"):
        data[k] = vector(rows[0][k], 3)
    if (
        not np.allclose(np.linalg.norm(data["quat"], axis=1), 1, atol=1e-4)
        or not np.isin(data["saturation"], [0, 1]).all()
    ):
        raise ValueError("invalid quaternion or mask")
    if not real:
        manifest = json.loads(cfg_path.with_name("manifest.json").read_text())
        if (
            manifest["step"] != h["step"]
            or h["model"] != manifest["sha256"]["motion.onnx"]
            or h["reference"] != manifest["sha256"][h["case"] + ".npz"]
            or len(rows) != 4 * (manifest["cases"][h["case"]]["frames"] - 1)
        ):
            raise ValueError("replay manifest mismatch")
    cfg = json.loads(cfg)
    if cfg["asset"] != SHA or cfg["sha"] != h["train_sha"]:
        raise ValueError("asset/recipe mismatch")
    if not real:
        drives = Drives(cfg["drives"])

        if not np.allclose(
            data["actual_target"],
            REST + drives.scale * data["actual_action"],
            rtol=0,
            atol=1e-7,
        ):
            raise ValueError("action/target mismatch")
    return h, data, cfg


def replay_targets(asset, cfg, d):
    from .rollout import scene

    drives = Drives(cfg["drives"])
    model = scene(asset, cfg["drives"])
    s = mj.MjData(model)
    if abs(model.opt.timestep - 0.005) > 1e-10:
        raise ValueError("physics clock")
    s.qpos[:] = np.r_[d["root_pos_w"], d["quat"][0], d["q"][0]]
    s.qvel[:] = np.r_[d["root_lin_vel_w"], d["gyro"][0], d["dq"][0]]
    mj.mj_forward(model, s)
    out = []
    for i, target in enumerate(d["actual_target"]):
        if i and i % 4 == 0:
            mj.mj_forward(model, s)
        _, tau = drives.pd(target, s.qpos[7:], s.qvel[6:])
        s.ctrl[:] = tau
        out.append(np.r_[s.qpos[7:], s.qvel[6:], tau[BODY]])
        mj.mj_step(model, s)
        if not np.isfinite(s.qpos).all() or abs(s.time - (i + 1) * 0.005) > 1e-6:
            raise ValueError("physics reset")
    return np.split(np.array(out), [30, 60], axis=1)


def metrics(d, sim):
    q, dq, tau = sim
    applied = d["applied_tau"]
    applied = applied[:, BODY] if applied.shape[1] == 30 else applied

    def summarize(a, keys):
        return dict(
            rmse=float(np.sqrt(np.mean(a * a))),
            max_abs=float(np.max(np.abs(a))),
            by_axis_rmse=dict(
                zip(keys, np.sqrt(np.mean(a * a, axis=0)).tolist(), strict=True)
            ),
        )

    return dict(
        position_rad=summarize(q - d["q"], BODY30),
        velocity_rad_s=summarize(dq - d["dq"], BODY30),
        command_nm=summarize(tau - applied, BODY28),
        observed_tracking_rad=summarize(d["q"] - d["reference_q"], BODY30),
    )


def fit_axis(u, y, sat, validation):
    # Exploratory closed-loop current/torque response, not a mechanical inertia estimate.
    # y[t] = a y[t-1] + b u[t-lag] + c; held-out y is never used to pick lag.
    def design(u, y, sat, lag):
        t = np.arange(11, len(u))
        keep = ~np.asarray(sat, dtype=bool)[t - lag]
        t = t[keep]
        return np.c_[y[t - 1], u[t - lag], np.ones(len(t))], y[t]

    fits = []
    for lag in range(1, 11):
        X, z = design(u, y, sat, lag)
        if len(z) < 200 or X[:, 1].std() < 0.1 or np.linalg.cond(X) > 1e4:
            continue
        w = np.linalg.lstsq(X, z, rcond=None)[0]
        if not 0 <= w[0] < 1 or w[1] <= 0:
            continue
        fits.append((float(np.mean((X @ w - z) ** 2)), lag, w))
    if not fits:
        return dict(status="insufficient_excitation_or_invalid_fit")
    _, lag, w = min(fits, key=lambda t: t[0])
    X, z = design(*validation, lag)
    if len(z) < 200 or X[:, 1].std() < 0.1:
        return dict(status="insufficient_validation")
    rmse = float(np.sqrt(np.mean((X @ w - z) ** 2)))
    baseline = float(np.sqrt(np.mean((X[:, 0] - z) ** 2)))
    return dict(
        status="candidate" if rmse < baseline else "no_gain_vs_hold",
        lag_ms=lag * 5,
        dc_gain=float(w[1] / (1 - w[0])),
        pole=float(w[0]),
        offset_nm=float(w[2] / (1 - w[0])),
        validation_rmse_nm=rmse,
        hold_rmse_nm=baseline,
    )


def identify(train, valid):
    h, d, _ = train
    v, y, _ = valid
    if (
        h["mode"] != "executed"
        or v["mode"] != "executed"
        or h["owner_run_id"] == v["owner_run_id"]
        or h["reference"] == v["reference"]
        or any(h[k] != v[k] for k in ("sdk_sha256", "model", "config"))
    ):
        raise ValueError(
            "need distinct executed runs and references with matched SDK/model/config"
        )

    def axis(x, j):
        return tuple(
            x[k][:, j] for k in ("applied_tau", "actuator_feedback", "saturation")
        )

    return {name: fit_axis(*axis(d, j), axis(y, j)) for j, name in enumerate(BODY28)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("log", "config", "asset"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--validation",
        type=Path,
        help="independent executed feedback log; enables offline system ID",
    )
    args = p.parse_args()
    train = load(args.log, args.config)
    h, d, cfg = train
    result = dict(
        mode=h["mode"],
        case=h["case"],
        samples=len(d["q"]),
        model=h["model"],
        config=h["config"],
        reference=h["reference"],
        input_sha256=hashlib.sha256(args.log.read_bytes()).hexdigest(),
        engine=mj.__version__,
        simulation="Body30 nominal head PD surrogate, free base, logged targets, no state resets",
        calibration_written=False,
    )
    if args.validation:
        result["response"] = identify(train, load(args.validation, args.config))
        result["validation_sha256"] = hashlib.sha256(
            args.validation.read_bytes()
        ).hexdigest()
    result.update(metrics(d, replay_targets(args.asset, cfg, d)))
    print(json.dumps(result, allow_nan=False, indent=2))
