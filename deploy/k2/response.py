"""Read owner telemetry. Keep R5, joint-space torque and drive counts separate."""

import csv
import gzip
import json
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np

from deploy.supported import PILOT, SLOTS, plant
from supersonic.actuation import profile
from supersonic.asset import BODY30, REST, SHA
from supersonic.transmission import PilotMapping

# R5 single-leg slots -> MJCF order, independently of numerical motor aliases.
ORDER = np.array([1, 0, 2, 3, 4, 5, 7, 6, 8, 9, 10, 11])
SIGN = np.array([1] * 6 + [-1, -1, 1, 1, 1, -1])
ARM = [16, 23]


def write(out, report):
    out.mkdir(exist_ok=True)
    (out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    if report["joints"]:
        with (out / "joints.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(report["joints"][0]))
            writer.writeheader()
            writer.writerows(report["joints"])
    print(report["comparison"], out, sep="\n")
    return report


def legacy(path):
    """Old host log has neither an enabled-mode marker nor measured torque."""
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
        columns = next(csv.reader(f))
        names = [
            side + "_" + axis
            for side in ("L", "R")
            for axis in ("yaw", "roll", "thigh", "knee", "ap", "ar")
        ]
        if columns != ["t_s"] + [
            n + "_" + s for n in names for s in ("ref", "act", "err", "tau")
        ]:
            raise ValueError("expected team leg_cst_pd_tau CSV")
        a = np.loadtxt(f, delimiter=",")
    if not np.isfinite(a).all() or not np.all(np.diff(a[:, 0]) > 0):
        raise ValueError("invalid legacy time or sample")
    x = a[:, 1:].reshape(-1, 12, 4)
    stats = []
    for j, n in enumerate(names):
        ref, y, _, raw = x[:, j].T
        stats.append(
            {
                "motor": n,
                "unit": "deg" if j % 6 < 2 else "mm",
                "reference_span": float(np.ptp(ref)),
                "measured_span": float(np.ptp(y)),
                "rmse": float(np.sqrt(np.mean((ref - y) ** 2))),
                "p95_abs": float(np.percentile(abs(ref - y), 95)),
                "peak_command_raw": float(abs(raw).max()),
            }
        )
    out = path.with_name(path.name + ".gap")
    out.mkdir(exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(6, 2, figsize=(13, 12), sharex=True, layout="constrained")
    for j, axis in enumerate(axes.T.flat):
        axis.plot(a[:, 0], x[:, j, 0], lw=0.7, label="R5 reference")
        axis.plot(a[:, 0], x[:, j, 1], lw=0.7, label="feedback")
        axis.set_title(names[j] + " (" + stats[j]["unit"] + ")", fontsize=10)
    axes[0, 0].legend(fontsize=8)
    fig.supxlabel("log time (s)")
    fig.savefig(out / "legs.png", dpi=120)
    plt.close(fig)
    return write(
        out,
        {
            "comparison": "historical controller CSV, R5 only",
            "samples": len(a),
            "elapsed_s": float(a[-1, 0] - a[0, 0]),
            "period_ms_p50_p95_max": np.percentile(
                np.diff(a[:, 0]) * 1000, [50, 95, 100]
            ).tolist(),
            "source": sha256(path.read_bytes()).hexdigest(),
            "joints": stats,
        },
    )


def unpack(h, rows):
    stage = h["stage"]
    legs = stage in ("lower", "mixed")
    arms = stage in ("upper", "mixed")
    mapping = PilotMapping(PILOT)
    expected = list(range(18, 30)) if legs else []
    if arms:
        expected = [4, 11] + expected
    if (
        stage not in ("upper", "lower", "mixed", "inspect")
        or tuple(m[1] for m in h["motors"]) != mapping.names
        or [i for i, m in enumerate(h["motors"]) if m[3]] != expected
        or h["hz"] != 200
        or h["ref_hz"] != 50
        or h["support"] != "suspended"
        or h["pd_space"] != "joint"
        or h["effort_scale"] != 0.5
        or h["dq_alpha"] != 0.25
        or h["kp"] != [150, 400, 200, 300, 60, 60]
        or h["kd"] != [30, 30, 15, 30, 10, 10]
    ):
        raise ValueError("wrong stage/layout/controller")

    def stack(name, shape):
        a = np.array([r[name] for r in rows], dtype=float)
        if a.shape != (len(rows), *shape) or not np.isfinite(a).all():
            raise ValueError(name)
        return a

    if any(
        r["tick"] != i or not r["bus"] <= r["t"] <= r["done"]
        for i, r in enumerate(rows)
    ):
        raise ValueError("sample or PDO clock")
    ns = np.array([r["t"] for r in rows], dtype=np.int64)
    if np.any(np.diff(ns) <= 0):
        raise ValueError("bad clock")
    d = {
        k: stack(k, (30,))
        for k in ["ref", "r5", "pdo", "vel_raw", "tau_raw", "sw", "error"]
    }
    if np.any(d["error"][:, expected]) or np.any(
        (d["sw"][:, expected].astype(int) & 0x6F) != 0x27
    ):
        raise ValueError("selected drive not clean and enabled")
    d["time"] = (ns - ns[0]) * 1e-9
    d["active"] = np.array(
        (list(range(12)) if legs else []) + (ARM if arms else []), int
    )
    # Only selected axes are scored. An unrelated wrist must not block leg data.
    initial = REST.copy()
    d["initial_mapping"] = "selected axes + REST for other fixed axes"
    try:
        initial, _ = mapping.decode(
            dict(pos_frame="r5", **{k: d["r5"][0, v] for k, v in SLOTS.items()})
        )
        d["initial_mapping"] = "Pilot validated full first pose"
    except (ValueError, ArithmeticError):
        pass
    for k in ("reference_q", "actual_target", "q"):
        d[k] = np.tile(initial, (len(ns), 1))
    d["saturation"] = np.zeros((len(ns), 28), bool)
    if arms:
        for k, v in (("reference_q", "ref"), ("actual_target", "pdo"), ("q", "r5")):
            d[k][:, ARM] = -np.deg2rad(d[v][:, [4, 11]])
    if legs:
        pd = stack("leg_pd", (12, 8))[:, ORDER, :]
        cmd = stack("leg_cmd_raw", (12,))[:, ORDER]
        qref, q, dq, p, damper, raw, limited, cap = np.moveaxis(pd, 2, 0)
        if (
            not np.allclose(p + damper, raw, atol=1e-7)
            or not np.allclose(
                p, 0.5 * np.tile(h["kp"], 2)[ORDER] * (qref - q), atol=1e-7
            )
            or not np.allclose(
                damper, -0.5 * np.tile(h["kd"], 2)[ORDER] * dq, atol=1e-7
            )
            or np.any(abs(cmd) > h["raw_cap"])
            or np.any(abs(limited) > cap + 1e-7)
        ):
            raise ValueError("PD unit, scaling or cap")
        d["leg_pd"] = pd
        d["leg_cmd_raw"] = cmd
        d["q"][:, :12] = q * SIGN
        d["actual_target"][:, :12] = qref * SIGN
        d["reference_q"][:, :12] = qref * SIGN
        for j, k in ((3, 21), (9, 27)):
            d["reference_q"][:, j] = [
                mapping.linear.knee_rod_mm_to_angle_rad(v) for v in d["ref"][:, k]
            ]
        d["saturation"][:, :12] = abs(raw) > cap + 1e-5
    d["dq"] = np.gradient(d["q"], d["time"], axis=0)
    return d


def simulate_owner(h, d, params):
    """Pelvis fixture, prescribed inactive pose, replay recorded post-planner inputs."""
    model = plant(params)
    s = mj.MjData(model)
    ids = d["active"]
    leg = np.intersect1d(ids, np.arange(12))
    arm = np.intersect1d(ids, ARM)
    inactive = np.setdiff1d(np.arange(30), ids)
    s.qpos[:] = d["q"][0]
    s.qvel[ids] = d["dq"][0, ids]
    kp = np.tile(h["kp"], 2)[ORDER] * h["effort_scale"]
    kd = np.tile(h["kd"], 2)[ORDER] * h["effort_scale"]
    alpha = h["dq_alpha"]
    # CSP gains are not exported. Use archived drive priors only as an approximation.
    arm_kp = np.array([params[BODY30[i]]["kp"] for i in arm])
    arm_kd = np.array([params[BODY30[i]]["kd"] for i in arm])
    arm_cap = np.array([params[BODY30[i]]["effort"] for i in arm])
    y = []
    v = []
    sat = np.zeros_like(d["saturation"])
    filt = np.zeros(12)
    prev = s.qpos[:12].copy()
    for i, target in enumerate(d["actual_target"]):
        s.qpos[inactive] = d["q"][0, inactive]
        s.qvel[inactive] = 0
        y.append(s.qpos.copy())
        v.append(s.qvel.copy())
        if len(leg):
            filt = (1 - alpha) * filt + alpha * (s.qpos[:12] - prev) * 200
            prev = s.qpos[:12].copy()
            tau = kp * (target[:12] - prev) - kd * filt
            cap = d["leg_pd"][i, :, 7]
            s.ctrl[:12] = np.clip(tau, -cap, cap)
            sat[i, :12] = abs(tau) > cap + 1e-5
        s.ctrl[arm] = np.clip(
            arm_kp * (target[arm] - s.qpos[arm]) - arm_kd * s.qvel[arm],
            -arm_cap,
            arm_cap,
        )
        dt = d["time"][i + 1] - d["time"][i] if i + 1 < len(d["time"]) else 0.005
        if not 0.001 <= dt <= 0.012:
            raise ValueError("invalid owner control period")
        model.opt.timestep = dt
        mj.mj_step(model, s)
        if not np.isfinite(s.qpos).all() or s.time < d["time"][i] - 1e-6:
            raise ValueError("simulation reset")
    return np.stack(y), np.stack(v), sat


def torque_plot(out, d):
    import matplotlib.pyplot as plt

    # Controller-side joint torques and drive counts do not share a unit or
    # necessarily a sign. Keep their plots on separate axes.
    fig, grid = plt.subplots(4, 2, figsize=(13, 9), sharex=True, layout="constrained")
    for col, j in enumerate((3, 9)):
        t = d["time"]
        a = grid[:, col]
        a[0].set_title(BODY30[j])
        pd = d["leg_pd"][:, j]
        for k, label in ((3, "P"), (4, "D"), (5, "P+D"), (6, "limited")):
            a[0].plot(t, pd[:, k], label=label, lw=1)
        a[0].set_ylabel("joint Nm")
        a[1].plot(t, d["leg_cmd_raw"][:, j], label="command")
        a[1].plot(t, d["tau_raw"][:, 18 + ORDER[j]], label="feedback", lw=0.8)
        a[1].set_ylabel("drive raw")
        a[2].plot(t, d["dq"][:, j], label="finite difference", lw=0.8)
        a[2].plot(t, pd[:, 2], label="PD velocity", lw=0.9)
        a[2].set_ylabel("rad/s")
        a[3].plot(t, d["q"][:, j] - d["reference_q"][:, j], label="tracking error")
        a[3].set_ylabel("rad")
        for ax in a:
            ax.legend(ncol=2, fontsize=8)
            ax.grid(alpha=0.18)
    fig.supxlabel("time (s)")
    fig.savefig(out / "knee_drive.png", dpi=120)
    plt.close(fig)


def analyze_native(path, folder, calibration, measures, plot, response):
    with path.open() as f:
        h = json.loads(next(f))
        rows = [json.loads(line) for line in f]
    if h["schema"] != "k2-stream-1" or h["samples"] != len(rows):
        raise ValueError("not a complete owner file")
    if h["source"] not in ("transport_test", "k2_owner"):
        raise ValueError("unexpected source")
    synthetic = h["source"] == "transport_test"
    out = path.with_name(path.name + ".gap")
    report = {
        "comparison": "transport test" if synthetic else "K2 controller",
        "header": h,
        "partial": h["reason"] != "complete" or bool(h["rc"]),
        "stop_confirmed": bool(h["disabled_confirmed"]) if h["enabled"] else None,
        "source": sha256(path.read_bytes()).hexdigest(),
        "samples": len(rows),
        "joints": [],
        "imu_reads": sum(bool(r["imu"]) for r in rows),
        "engine": mj.__version__,
    }
    if not synthetic:
        report["versions"] = (path.parent / "versions").read_text()
        if h["stage"] != report["versions"].splitlines()[0].split()[-1]:
            raise ValueError("owner metadata")
        if (
            h["stage"] != "inspect"
            and not report["partial"]
            and (not report["stop_confirmed"] or len(rows) != 2400)
        ):
            raise ValueError("missing final state confirmation")
    if len(rows) < 2:
        return write(out, report)
    d = unpack(h, rows)
    dt = float(np.median(np.diff(d["time"])))
    report["period_ms_p50_p95_max"] = np.percentile(
        np.diff(d["time"]) * 1000, [50, 95, 100]
    ).tolist()
    report["initial_mapping"] = d.pop("initial_mapping")
    if h["stage"] == "inspect":
        report["drive_errors"] = d["error"].max(axis=0).tolist()
        return write(out, report)
    cfg_path = folder / "config.json"
    cfg = json.loads(cfg_path.read_text())
    report["baseline"] = sha256(cfg_path.read_bytes()).hexdigest()
    if (
        cfg["asset"] != SHA
        or report["baseline"]
        != json.loads((folder / "manifest.json").read_text())["sha256"]["config.json"]
    ):
        raise ValueError("bundle mismatch")
    if calibration:
        cfg["drives"] = profile(None, calibration)
        report["calibration"] = sha256(calibration.read_bytes()).hexdigest()
        out = out.with_name(out.name + "-" + report["calibration"][:12])
    if not synthetic:
        # A run can outlive the version installed on the workstation.
        # Compare only when the full controller inputs and bundle match.
        recorded = {}
        for line in report["versions"].splitlines()[2:]:
            digest, name = line.split(maxsplit=1)
            recorded[Path(name).name] = digest
        for source in (
            cfg_path,
            folder / "motion.onnx",
            folder / "manifest.json",
            Path(__file__).with_name("inputs.sha256"),
            Path(__file__).with_name("libraries.sha256"),
        ):
            if recorded.get(source.name) != sha256(source.read_bytes()).hexdigest():
                raise ValueError("field version mismatch: " + source.name)
    sim = simulate_owner(h, d, cfg["drives"])
    for i, score in enumerate(measures(d, sim)):
        if i not in d["active"]:
            continue
        score.update(response(d["reference_q"][:, i], d["q"][:, i], dt))
        score["sim_lag_ms"] = response(d["reference_q"][:, i], sim[0][:, i], dt)[
            "lag_ms"
        ]
        score["controller"] = "joint PD" if i < 12 else "CSP"
        score["input_to_target_ms"] = response(
            d["reference_q"][:, i], d["actual_target"][:, i], dt
        )["lag_ms"]
        score["target_to_feedback_ms"] = response(
            d["actual_target"][:, i], d["q"][:, i], dt
        )["lag_ms"]
        score["raw_at_cap_fraction"] = score["raw_lag_ms"] = None
        if i >= 12:
            score["saturation_fraction"] = score["sim_saturation_fraction"] = None
        else:
            cmd = d["leg_cmd_raw"][:, i]
            score["raw_at_cap_fraction"] = float((abs(cmd) >= h["raw_cap"]).mean())
            score["raw_lag_ms"] = response(cmd, d["tau_raw"][:, 18 + ORDER[i]], dt)[
                "lag_ms"
            ]
        report["joints"].append(score)
    out.mkdir(exist_ok=True)
    np.savez_compressed(
        out / "response.npz", **d, sim_q=sim[0], sim_dq=sim[1], joint_names=BODY30
    )
    plot(out, {"mode": report["comparison"], "stage": h["stage"]}, d, sim)
    if "leg_pd" in d:
        torque_plot(out, d)
    return write(out, report)
