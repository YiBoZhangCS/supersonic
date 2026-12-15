"""Compare logged responses against one open-loop simulation from the same state."""

import argparse
import csv
import gzip
import json
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np

from supersonic import compare
from supersonic.actuation import profile
from supersonic.asset import BODY28, BODY30, SHA
from supersonic.control import BODY, vector
from supersonic.transmission import PilotMapping

from .supported import ASSET, BUNDLE, CONFIG, MANIFEST, PILOT, STAGES, digest, simulate


def response(target, measured, dt=0.005):
    err = measured - target
    lag = overshoot = None
    span = np.ptp(target)
    if span > 1e-5:
        # Maximum excursion outside the commanded envelope, including return.
        overshoot = float(
            max(0, measured.max() - target.max(), target.min() - measured.min())
        )
        # Fixed-length overlaps avoid the large-lag, short-overlap artifact.
        width = min(round(0.5 / dt), len(target) // 4)
        n = len(target) - width
        x = target[:n] - target[:n].mean()
        if width >= 2 and np.std(x) > 1e-5:

            def score(i):
                y = measured[i : i + n]
                y = y - y.mean()
                return float(x @ y / max(1e-20, np.linalg.norm(x) * np.linalg.norm(y)))

            scores = [score(k) for k in range(width + 1)]
            k = int(np.argmax(scores))
            if k < width and scores[k] > 0.5:
                lag = round(k * dt * 1000, 3)
    return {
        "rmse_rad": float(np.sqrt(np.mean(err**2))),
        "p95_abs_rad": float(np.percentile(abs(err), 95)),
        "lag_ms": lag,
        "overshoot_rad": overshoot,
    }


def fixture(h, rows):
    if (
        h["schema"] != "fixture-v1"
        or h["mode"] != "sim"
        or h["enabled"] is not False
        or h["stage"] not in STAGES
        or h["asset"] != SHA
        or h["servo_hz"] != 200
        or tuple(h["body28"]) != BODY28
        or h["fixture"] != "pelvis_fixed_no_ground"
        or len(rows) != 4 * h["frames"]
    ):
        raise ValueError("fixture identity/length")
    for i, r in enumerate(rows):
        if (
            r["kind"] != "sample"
            or r["tick"] != i
            or r["frame"] != i // 4
            or r["source_ns"] != i * 5000000
            or r["period_ns"] != 5000000
        ):
            raise ValueError("sample clock")
    d = {}
    for key, size in [
        ("q", 30),
        ("dq", 30),
        ("reference_q", 30),
        ("actual_target", 30),
        ("saturation", 28),
        ("p", 28),
        ("d", 28),
        ("pd_raw", 28),
        ("pd_limited", 28),
        ("action", 30),
        ("imu", 9),
        ("actuator_feedback", 30),
    ]:
        d[key] = np.stack([vector(r[key], size) for r in rows])
    if (
        digest(d["actual_target"]) != h["reference"]
        or not np.array_equal(d["reference_q"], d["actual_target"])
        or not np.allclose(d["p"] + d["d"], d["pd_raw"])
        or not np.array_equal(
            d["saturation"], abs(d["pd_raw"] - d["pd_limited"]) > 1e-5
        )
        or not np.allclose(d["actuator_feedback"][:, BODY], d["pd_limited"])
    ):
        raise ValueError("invalid reference/PD/feedback")
    return d


def r5(h, rows, end):
    """Only TCP request timing is available. Reconstruct positions offline."""
    from .leg_stream import SERVER, owner_args

    if (
        h["schema"] != "supported-v2"
        or h["stage"] != "lower"
        or h["server_sha256"] != SERVER
        or h["manifest_sha256"] != MANIFEST
        or h["motor_config_sha256"] != CONFIG
        or h["server_args"] != owner_args("lower")
        or h["online_policy"] is not False
    ):
        raise ValueError("R5 provenance")
    mapping = PilotMapping(PILOT)
    if tuple(h["motors"]) != mapping.names:
        raise ValueError("motor layout")
    times, poses, sends, targets = [], [], [], []
    pending = False
    seq = None
    for r in rows:
        if r["kind"] == "state" and not pending:
            obs = r["observation"]
            if (
                r["seq"] != obs["seq"]
                or r["source_ns"] != round(obs["t"] * 1e9)
                or (
                    times
                    and (
                        r["seq"] != seq + 1
                        or not 2e6 <= r["source_ns"] - times[-1] <= 30e6
                    )
                )
            ):
                raise ValueError("R5 feedback gap")
            seq = r["seq"]
            times.append(r["source_ns"])
            poses.append(mapping.decode(obs)[0])
        elif (
            r["kind"] == "request"
            and not pending
            and times
            and r["seq_before"] == seq
            and r["frame"] == len(sends)
            and set(r["tcp"]) == set(STAGES["lower"])
        ):
            sends.append(r["wall_ns"])
            targets.append(vector(r["target_q_rad"], 30))
            sent = r["send_ns"]
            pending = True
        elif (
            r["kind"] == "ack"
            and pending
            and r["frame"] == len(sends) - 1
            and r["reply"] == "ok"
            and 0 <= r["done_ns"] - sent < 20000000
        ):
            pending = False
        else:
            raise ValueError("R5 request/ACK sequence")
    if (
        pending
        or end["samples"] != len(times)
        or end["reason"] != "trajectory_sent"
        or len(sends) != h["frames"]
        or len(sends) != end["frames"]
        or len(sends) < 3
        or np.any(np.diff(sends) <= 0)
        or not 0 <= sends[0] - times[0] <= 50e6
        or abs(times[-1] - sends[-1]) > 50e6
    ):
        raise ValueError("incomplete R5 trial")
    t = (np.asarray(times) - times[0]) * 1e-9
    cmd = (np.asarray(sends) - times[0]) * 1e-9
    ts = np.arange(0, t[-1] + 1e-10, 0.005)
    q = np.column_stack([np.interp(ts, t, v) for v in np.asarray(poses).T])
    idx = np.searchsorted(cmd, ts, side="right") - 1
    target = np.asarray(targets)[idx.clip(0)]
    target[idx < 0] = poses[0]
    return {
        "q": q,
        "dq": np.gradient(q, 0.005, axis=0),
        "actual_target": target,
        "reference_q": target,
        "saturation": None,
    }


def read(path, folder):
    if not path.name.endswith(".jsonl.gz"):
        raise ValueError("partial log")
    with gzip.open(path, "rt") as f:
        h = json.loads(next(f))
        if h["kind"] != "header" or tuple(h["body30"]) != BODY30:
            raise ValueError("Body30 header")
        cfgpath = folder / "config.json"
        if h["mode"] in ("executed", "replay"):
            return compare.load(path, cfgpath)
        manifest = json.loads((folder / "manifest.json").read_text())
        raw = cfgpath.read_bytes()
        if (
            h["config"] != sha256(raw).hexdigest()
            or h["config"] != manifest["sha256"]["config.json"]
            or h["model"] != manifest["sha256"]["motion.onnx"]
            or h["train_sha"] != manifest["train_sha"]
        ):
            raise ValueError("model/config identity")
        rows = [json.loads(line) for line in f]
    if not rows:
        raise ValueError("empty log")
    end = rows.pop()
    if len(rows) < 2 or end["kind"] != "end":
        raise ValueError("incomplete")
    if h["mode"] == "passive8848":
        if (
            h["enabled"] is not False
            or h["schema"] != 1
            or end["samples"] != len(rows)
            or any(
                r["kind"] != "sample"
                or r["actual_target"] is not None
                or r["applied_tau"] is not None
                for r in rows
            )
        ):
            raise ValueError("passive log contract")
        ns = np.array([r["source_ns"] for r in rows], dtype=np.int64)
        if (
            np.any(np.diff([r["seq"] for r in rows]) != 1)
            or np.any(np.diff(ns) < 2e6)
            or np.any(np.diff(ns) > 30e6)
        ):
            raise ValueError("passive clock")
        data = {
            k: np.stack([vector(r[k], n) for r in rows])
            for k, n in (
                ("q", 30),
                ("dq", 30),
                ("gyro", 3),
                ("acc", 3),
                ("action", 30),
                ("target", 30),
            )
        }
        data["time"] = (ns - ns[0]) * 1e-9
    elif h["mode"] == "r5_relative":
        data = r5(h, rows, end)
    elif (
        h["mode"] == "sim"
        and end["samples"] == len(rows)
        and end["reason"] == "complete"
    ):
        data = fixture(h, rows)
    else:
        raise ValueError(
            "no executed targets: passive/partial logs cannot establish tracking"
        )
    return h, data, json.loads(raw)


def replay(h, d, cfg):
    if h["mode"] in ("executed", "replay"):
        q, dq, _ = compare.replay_targets(ASSET, cfg, d)
        from supersonic.control import Drives

        drives = Drives(cfg["drives"])
        raw, limited = drives.pd(d["actual_target"], q, dq)
        return q, dq, abs(raw[:, BODY] - limited[:, BODY]) > 1e-5
    rows = list(simulate(cfg["drives"], d["actual_target"], d["q"][0], d["dq"][0]))
    return tuple(np.stack([x[k] for x in rows]) for k in ("q", "dq", "saturation"))


def measures(d, sim):
    q, dq, sat = sim
    for i, n in enumerate(BODY30):
        ref = d["reference_q"][:, i]
        target = d["actual_target"][:, i]

        def ratio(a, n=n):
            if a is not None and n in BODY28:
                return float(a[:, BODY28.index(n)].mean())

        yield dict(
            joint=n,
            **response(ref, d["q"][:, i]),
            **{"sim_" + k: v for k, v in response(ref, q[:, i]).items()},
            target_rmse_rad=float(np.sqrt(np.mean((d["q"][:, i] - target) ** 2))),
            gap_rmse_rad=float(np.sqrt(np.mean((q[:, i] - d["q"][:, i]) ** 2))),
            gap_dq_rmse_rad_s=float(np.sqrt(np.mean((dq[:, i] - d["dq"][:, i]) ** 2))),
            saturation_fraction=ratio(d["saturation"]),
            sim_saturation_fraction=ratio(sat),
        )


def plot(out, h, d, sim):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = d.get("time", np.arange(len(d["q"])) / 200)
    for group, axes in [
        ("legs", range(12)),
        ("trunk_head", range(12, 16)),
        ("arms", range(16, 30)),
    ]:
        if "active" in d:
            axes = [i for i in axes if i in d["active"]]
            if not axes:
                continue
        fig, grid = plt.subplots(
            len(axes) // 2,
            2,
            figsize=(13, len(axes) * 1.05),
            sharex=True,
            squeeze=False,
            layout="constrained",
        )
        for ax, i in zip(grid.flat, axes, strict=True):
            lines = [(d["q"], "#12629a", "logged", "-")]
            if sim is not None:
                lines = [
                    (d["reference_q"], "#89949f", "reference", ":"),
                    (d["actual_target"], "#c27610", "target", "-"),
                    *lines,
                    (sim[0], "#bd2955", "re-sim", "--"),
                ]
            for y, c, label, ls in lines:
                ax.plot(t, y[:, i], color=c, label=label, ls=ls, lw=1.3)
            name = BODY30[i]
            if name in BODY28 and d.get("saturation") is not None:
                hit = d["saturation"][:, BODY28.index(name)].astype(bool)
                ax.plot(t[hit], d["q"][hit, i], "r.", ms=2)
            ax.set_title(name, loc="left", fontsize=10)
            ax.grid(alpha=0.18)
        grid.flat[0].legend(fontsize=8, ncol=2)
        fig.suptitle(
            f"{h['mode']} / {h['stage']}  |  {group}  |  red dots = logged saturation"
        )
        fig.supxlabel("time (s)")
        fig.supylabel("joint angle (rad)")
        fig.savefig(out / (group + ".png"), dpi=120)
        plt.close(fig)


def policy_preview(out, data, cfg):
    """Offline on actual shadow samples. Screen the arm path even if a leg fails."""
    from collections import Counter

    from supersonic.control import GROUP_IDX, HEAD, Drives
    from supersonic.dispatch import Routing

    drives = Drives(cfg["drives"])
    route = Routing(PilotMapping(PILOT), drives)
    counts = Counter()
    with gzip.open(out / "pd_preview.jsonl.gz", "wt") as f:
        for i, t in enumerate(data["time"]):
            q, dq, action, target = (
                data[k][i] for k in ("q", "dq", "action", "target")
            )
            p = drives.kp * (target - q)
            d = -drives.kd * dq
            raw, tau = drives.pd(target, q, dq)
            row = {
                "t": float(t),
                "p": p[BODY].tolist(),
                "d": d[BODY].tolist(),
                "raw_nm": raw[BODY].tolist(),
                "limited_nm": tau[BODY].tolist(),
                "writable": False,
            }
            for key, groups in [
                ("upper", ("arm",)),
                ("body28", tuple(GROUP_IDX)),
            ]:
                proposal = {
                    "action": action,
                    "target": target,
                    "pd_limited": tau[BODY],
                    "head_rad": target[HEAD],
                    "groups_nm": {g: tau[GROUP_IDX[g]] for g in groups},
                }
                try:
                    row[key] = route.inspect(q, dq, proposal)
                    counts[key + "_converted"] += 1
                    counts.update(key + "_" + k for k in row[key]["blocked"])
                except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                    row[key] = {"rejected": str(exc), "writable": False}
                    counts[key + "_rejected"] += 1
            f.write(json.dumps(row, allow_nan=False) + "\n")
    return dict(counts)


def analyze(path, folder=BUNDLE, calibration=None):
    if path.name.endswith((".csv", ".csv.gz")):
        from .k2.response import legacy

        return legacy(path)
    if path.name in ("capture.jsonl", "capture.jsonl.partial", "test-only.jsonl"):
        from .k2.response import analyze_native

        return analyze_native(path, folder, calibration, measures, plot, response)
    h, d, cfg = read(path, folder)
    cal = None
    if calibration:
        cfg["drives"] = profile(None, calibration)
        cal = sha256(calibration.read_bytes()).hexdigest()
    if h["mode"] == "passive8848":
        if calibration:
            raise ValueError("no applied targets for calibration")
        sim = None
        scores = [
            {
                "joint": n,
                "min_rad": float(d["q"][:, i].min()),
                "max_rad": float(d["q"][:, i].max()),
                "peak_abs_rad_s": float(abs(d["dq"][:, i]).max()),
            }
            for i, n in enumerate(BODY30)
        ]
    else:
        sim = replay(h, d, cfg)
        scores = list(measures(d, sim))
        if h["mode"] == "r5_relative":
            scores = scores[:12]
    label = {
        "passive8848": "passive observations only, no applied targets",
        "sim": "fixed pelvis simulation self-check",
        "replay": "archived simulation",
        "executed": "measured full-body vs free base",
        "r5_relative": "TCP request vs fixed pelvis approximation, interpolated feedback, unknown torque",
    }[h["mode"]]
    report = {
        "comparison": label,
        "source": sha256(path.read_bytes()).hexdigest(),
        "model": h["model"],
        "config": h["config"],
        "reference": h.get(
            "reference", digest(d["reference_q"]) if "reference_q" in d else None
        ),
        "asset": SHA,
        "calibration": cal,
        "engine": mj.__version__,
        "source_engine": h.get("engine"),
        "analysis_period_ms_p50_p95_max": np.percentile(
            np.diff(d["time"]) * 1000, [50, 95, 100]
        ).tolist()
        if "time" in d
        else [5, 5, 5],
        "samples": len(d["q"]),
        "stage": h["stage"],
        "joints": scores,
    }
    out = path.with_name(path.name[:-9] + ("-" + cal[:12] if cal else "") + ".gap")
    out.mkdir(exist_ok=True)
    plot(out, h, d, sim)
    if h["mode"] == "passive8848":
        report["pd_preview"] = policy_preview(out, d, cfg)
    if sim is not None:
        np.savez_compressed(
            out / "response.npz",
            joint_names=BODY30,
            q=d["q"],
            dq=d["dq"],
            reference=d["reference_q"],
            target=d["actual_target"],
            sim_q=sim[0],
            sim_dq=sim[1],
            sim_saturation=sim[2],
            body28=BODY28,
        )
    with (out / "joints.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(scores[0]))
        w.writeheader()
        w.writerows(scores)
    (out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(label, out, sep="\n")
    return report


def candidate(folder, joint, field, value, evidence, output):
    """Change one physical parameter while keeping the action contract fixed."""
    import tempfile

    m = json.loads((folder / "manifest.json").read_text())
    raw = (folder / "config.json").read_bytes()
    cfg = json.loads(raw)
    if sha256(raw).hexdigest() != m["sha256"]["config.json"] or cfg["asset"] != SHA:
        raise ValueError("baseline version")
    if field not in ("armature", "effort", "stall", "velocity") or not evidence.strip():
        raise ValueError("need a drive parameter and supporting evidence")
    keys = ("kp", "kd", "scale", "armature", "velocity", "effort", "stall")
    table = {n: {k: cfg["drives"][n][k] for k in keys} for n in BODY30}
    table[joint][field] = value
    data = {
        "asset_sha256": SHA,
        "evidence": evidence,
        "baseline_sha256": sha256(raw).hexdigest(),
        "joints": table,
    }
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with tempfile.TemporaryDirectory() as td:
        test = Path(td) / "candidate.json"
        test.write_text(text)
        profile(None, test)
    with output.open("x") as f:
        f.write(text)
    print(output, sha256(output.read_bytes()).hexdigest())


def calibrate():
    p = argparse.ArgumentParser(
        description="Create a single-change calibration for review"
    )
    p.add_argument("joint", choices=BODY30)
    p.add_argument("field", choices=["armature", "effort", "stall", "velocity"])
    p.add_argument("value", type=float)
    p.add_argument("--evidence", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bundle", type=Path, default=BUNDLE)
    a = p.parse_args()
    candidate(a.bundle, a.joint, a.field, a.value, a.evidence, a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs", type=Path, nargs="+")
    p.add_argument("--bundle", type=Path, default=BUNDLE)
    p.add_argument("--calibration", type=Path)
    args = p.parse_args()
    for path in args.logs:
        analyze(path, args.bundle, args.calibration)
