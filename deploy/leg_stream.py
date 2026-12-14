"""On-site R5 leg client. Never starts a master or changes its configuration."""

import fcntl
import gzip
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import zmq

from deploy.supported import (
    ALL,
    BODY30,
    CONFIG,
    HZ,
    MANIFEST,
    SLOTS,
    STAGES,
    PilotMapping,
    check_bounds,
    checked,
    flat,
    limits,
    pack,
    plan,
    reference,
    vector,
)

SITE_BUNDLE = Path("/home/kepler/supersonic/artifacts/team-230000-v2")
CLIENT = "994cd1993c2a56ab26c9021be2f8b4797e41406e2b4c23fd79b86623e6fa4c21"
BASE = Path("/home/kepler/zsx/kepler_tcp")
SERVER = "58f0680eeba777dd64ceb0dcc52f1d109a9a395b60bec20674d6f17ba604d3a8"
# No validated polarity, loaded CST recovery or knee fault clearance in the
# handoff. An operator flag cannot supply that evidence.
RELEASED_LEG_SERVERS: frozenset[str] = frozenset()


def owner_args(stage):
    if stage != "lower":
        raise ValueError("no upper CST in this owner")
    # Explicit group mask, loopback-only, stop-on-overspeed, no finger devices.
    args = [
        "--stream",
        "--host",
        "127.0.0.1",
        "--port",
        "9528",
        "--groups",
        ",".join(ALL),
        "--enable-groups",
        ",".join(STAGES[stage]),
        "--enable-at-start",
        "--enable-settle-ms",
        "500",
        "--ruckig",
        "--ctrl-hz",
        "200",
        "--speed",
        "3",
        "--min-seg",
        "0.05",
        "--quiet-recv",
        "--overspeed-mode",
        "stop",
        "--state-zmq-pub",
        "tcp://127.0.0.1:8848",
        "--state-zmq-hz",
        "100",
        "--warmup",
        "60",
    ]
    if stage != "upper":
        args += [
            "--leg-ctrl",
            "pd",
            "--leg-pd-space",
            "joint",
            "--leg-pd-active",
            "--leg-pd-effort-scale",
            "0.5",
            "--leg-pd-latch-clamp",
            "--leg-pd-dq-max",
            "40",
            "--leg-pd-raw-limit",
            "80",
            "--leg-pd-dq-cut",
            "20",
            "--leg-pd-timeout-ms",
            "250",
        ]
    return args


def verify_owner(stage):
    binary = BASE / "build/server/upper_body_tcp_server"
    checked(binary, SERVER)
    expected = [str(binary), *owner_args(stage)]
    owners = []
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = os.fsdecode(path.read_bytes()).rstrip("\0").split("\0")
        except (OSError, UnicodeError):
            continue
        if Path(argv[0]).name == "upper_body_tcp_server":
            if argv != expected:
                raise ValueError("unexpected stream binary/flags or stage")
            owners.append(int(path.parent.name))
    if len(owners) != 1:
        raise ValueError("need one site-owned stream server")
    return owners[0]


def feedback(sub, last=None):
    if not sub.poll(50):
        raise TimeoutError("missing feedback")
    topic, payload = sub.recv_multipart()
    if topic != b"observation.json":
        raise ValueError("unexpected topic")
    r = json.loads(payload)
    if (
        not isinstance(r["seq"], int)
        or r["seq"] < 0
        or not 0 <= time.time() - r["t"] <= 0.05
    ):
        raise ValueError("bad feedback timestamp/seq")
    if last is not None and (
        r["seq"] != last["seq"] + 1 or not 0.002 <= r["t"] - last["t"] <= 0.03
    ):
        raise ValueError("discontinuous feedback")
    for key in ("gyro", "rpy", "acc"):
        vector(r["imu"][key], 3)
    return r


def receive(sub, bounds, last=None):
    r = feedback(sub, last)
    raw = flat(r)
    check_bounds(raw, bounds)
    return r, raw


def require_release(stage):
    if stage != "lower":
        raise SystemExit("现有 stream 上身为 CSP，未核实腰臂 CST 和肘腕映射，拒绝发令")
    if SERVER not in RELEASED_LEG_SERVERS:
        raise SystemExit("未核实现场腿部极性、膝故障恢复和超时接管，拒绝连接或发令")


def trial(stage, mapping, offsets, bounds, units, sub, client, owner):
    require_release(stage)
    INFO = json.loads(checked(SITE_BUNDLE / "manifest.json", MANIFEST))
    # No device IO before the site has explicitly brought up a matching owner.
    if not sub.poll(1500):
        raise TimeoutError("no local observation source")
    first, _ = receive(sub, bounds)
    q, raw, step = plan(mapping, first, offsets, bounds, units)
    active = np.concatenate([np.arange(30)[SLOTS[g]] for g in STAGES[stage]])
    # Do not close a live 50 Hz loop around Pilot's expensive wrist IK. Run the
    # checked inverse once for the start, then only after capture on the PC.
    if not client.connect().startswith("ready ethercat upper_body (R5 deg/mm) "):
        raise ValueError("unexpected controller banner")
    if verify_owner(stage) != owner:
        raise ValueError("owner changed")
    # Discard the planning interval, never skip a sample during playback.
    for _ in range(64):
        if not sub.poll(0):
            break
        sub.recv_multipart()
    else:
        raise TimeoutError("feedback backlog")
    last = None
    for _ in range(10):
        last, measured = receive(sub, bounds, last)
        if np.any(abs(measured[active] - raw[0, active]) > step[active] * 0.5):
            raise ValueError("start pose moved; no motion sent")
    yield {
        "kind": "header",
        "schema": "supported-v2",
        "mode": "r5_relative",
        "stage": stage,
        "step": 230000,
        "owner": owner,
        "server_sha256": SERVER,
        "manifest_sha256": MANIFEST,
        "groups": STAGES[stage],
        "server_args": owner_args(stage),
        "body30": BODY30,
        "motors": mapping.names,
        "units": units,
        "hz": HZ,
        "servo_hz_nominal": 200,
        "stream_hz_nominal": 100,
        "motor_config_sha256": CONFIG,
        "config": INFO["sha256"]["config.json"],
        "model": INFO["sha256"]["motion.onnx"],
        "train_sha": INFO["train_sha"],
        "initial": first,
        "action": None,
        "applied_tau": None,
        "pd_source": "unavailable",
        "frames": len(q),
        "clock": "K2 Unix ns + monotonic ns",
        "measured_torque": None,
        "online_policy": False,
    }
    # Limit the observed error to at most the planned excursion plus a single
    # command-period allowance. This is an abort criterion, not a motor limit.
    excursion = np.ptp(raw, axis=0)
    tracking = excursion + 4 * step
    start = time.monotonic_ns()
    samples = 0
    i = 0
    while i < len(q):
        r, actual = receive(sub, bounds, last)
        now = time.monotonic_ns()
        prev = max(i - 1, 0)
        yield {
            "kind": "state",
            "receive_ns": now,
            "source_ns": round(r["t"] * 1e9),
            "period_ns": round((r["t"] - last["t"]) * 1e9),
            "seq": r["seq"],
            "observation": r,
        }
        samples += 1
        if np.any(abs(actual[active] - raw[prev, active]) > tracking[active]):
            raise ValueError("tracking deviation")
        if np.any(abs(actual[active] - flat(last)[active]) > step[active] * 8):
            raise ValueError("feedback jump")
        last = r
        planned = start + i * 20_000_000
        if now < planned:
            continue
        if now - planned >= 20_000_000:
            raise TimeoutError("missed playback frame")
        if i == 0 and np.any(abs(actual[active] - raw[0, active]) > step[active] * 0.5):
            raise ValueError("stale first target")
        packet = pack(raw[i], stage)
        sent = time.monotonic_ns()
        wall = time.time_ns()
        if sent - planned >= 20_000_000 or abs(wall - round(r["t"] * 1e9)) > 50_000_000:
            raise TimeoutError("late send")
        yield {
            "kind": "request",
            "frame": i,
            "scheduled_ns": planned,
            "send_ns": sent,
            "wall_ns": wall,
            "seq_before": r["seq"],
            "target_q_rad": q[i].tolist(),
            "tcp": packet,
        }
        ack = client.stream_pose(packet, speed=3.0, timeout=0.02)
        end = time.monotonic_ns()
        yield {"kind": "ack", "frame": i, "done_ns": end, "reply": ack}
        if ack != "ok" or end - sent >= 20_000_000:
            raise ValueError("late or invalid ACK")
        i += 1
    yield {"kind": "end", "frames": i, "samples": samples, "reason": "trajectory_sent"}


def onsite(stage, path, logs):
    """Foreground on the controller only, against the unique pre-existing owner."""
    require_release(stage)
    if (
        not sys.stdin.isatty()
        or os.geteuid() == 0
        or Path.home() != Path("/home/kepler")
    ):
        raise ValueError("local operator terminal required")
    from supersonic.shadow import emit_stream

    logs.mkdir(parents=True, exist_ok=True)
    with (logs / "player.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        owner = verify_owner(stage)
        mapping = PilotMapping("/home/kepler/pilot")
        bounds, units = limits(BASE, mapping.names)
        q = reference(path, stage, np.zeros(30), SITE_BUNDLE)
        offsets = q - q[0]
        # Keep even custom references inside the reviewed preset envelope.
        preset = reference(None, stage, np.zeros(30), SITE_BUNDLE)
        if np.any(offsets < preset.min(0)) or np.any(offsets > preset.max(0)):
            raise ValueError("outside leg probe envelope")
        source = BASE / "server/mock/mock_client_reset.py"
        module = importlib.util.module_from_spec(
            importlib.util.spec_from_file_location("k2_client", source)
        )
        checked(source, CLIENT)
        module.__spec__.loader.exec_module(module)
        client = module.ResetClient("127.0.0.1", 9528, read_timeout=0.5)
        out = logs / f"{time.time_ns()}-r5-lower.jsonl.gz"
        part = out.with_name(out.name + ".partial")
        print(part, flush=True)
        with (
            zmq.Context() as ctx,
            ctx.socket(zmq.SUB) as sub,
            gzip.open(part, "xt", compresslevel=1) as sink,
        ):
            sub.setsockopt(zmq.LINGER, 0)
            sub.setsockopt(zmq.RCVHWM, 32)
            sub.setsockopt(zmq.SUBSCRIBE, b"observation.json")
            sub.connect("tcp://127.0.0.1:8848")
            try:
                emit_stream(
                    trial(stage, mapping, offsets, bounds, units, sub, client, owner),
                    sink,
                )
            finally:
                client.close()
        part.rename(out)
        print(out)
