"""No actuator API. Emit replay or passive shadow telemetry to a bounded stdout stream."""

import argparse
import hashlib
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .asset import BODY28, BODY30
from .control import BODY, DIV, Shadow, bundle, vector


def load_npz(folder, manifest, name):
    p = folder / name
    if hashlib.sha256(p.read_bytes()).hexdigest() != manifest["sha256"][name]:
        raise ValueError("trace/reference hash")
    with np.load(p, allow_pickle=False) as v:
        return dict(v)


def replay(trace):
    for i, (p, v) in enumerate(zip(trace["qpos"], trace["qvel"], strict=True)):
        yield dict(
            seq=i,
            source_ns=i * 5000000,
            q=p[7:],
            dq=v[6:],
            quat=p[3:7],
            gyro=v[3:6],
            acc=trace["sensors"][i, 6:9].tolist(),
            applied_prev=trace["action"][i - 1] if i else np.zeros(30),
            actual_action=trace["action"][i].tolist(),
            actual_target=trace["target"][i].tolist(),
            actuator_feedback=trace["prior_force"][i].tolist(),
            applied_tau=trace["limited"][i].tolist(),
            feedback_kind="simulation_pre_step_actuator_force",
            raw_r5=None,
            raw_imu=dict(
                gyro=trace["sensors"][i, :3].tolist(),
                acc=trace["sensors"][i, 6:9].tolist(),
            ),
            root_pos_w=p[:3].tolist(),
            root_lin_vel_w=v[:3].tolist(),
            fingers=None,
        )


def passive(motion, seconds, pilot):
    # No EtherCAT, MotorApi construction, service startup, TCP commands or handshake.
    import zmq

    from .transmission import PilotMapping

    mapping = PilotMapping(pilot)
    with zmq.Context() as ctx, ctx.socket(zmq.SUB) as sub:
        sub.setsockopt(zmq.LINGER, 0)
        sub.setsockopt(zmq.RCVHWM, 8)
        sub.setsockopt(zmq.SUBSCRIBE, b"observation.json")
        sub.connect("tcp://127.0.0.1:8848")
        last = None
        start = None
        last_emit = None
        heading = None
        while True:
            if not sub.poll(1500):
                raise TimeoutError("no existing 8848 source; do not start a controller")
            topic, payload = sub.recv_multipart()
            if topic != b"observation.json":
                continue
            r = json.loads(payload)
            stamp = round(float(r["t"]) * 1e9)
            seq = int(r["seq"])
            imu = r["imu"]
            if abs(time.time_ns() - stamp) > 50_000_000:
                raise ValueError("stale 8848 sample")
            q, raw = mapping.decode(r)
            gyro = vector(imu["gyro"], 3)
            acc = vector(imu["acc"], 3)
            angles = vector(imu["rpy"], 3)
            if last is None:
                last = (seq, stamp, q)
                continue
            dt = (stamp - last[1]) * 1e-9
            if seq != last[0] + 1 or not 0.002 <= dt <= 0.03:
                raise ValueError("source discontinuity")
            dq = (q - last[2]) / dt
            last = (seq, stamp, q)
            if start is None:
                start = stamp
                ref0 = Rotation.from_quat(motion["root_quat_w"][0, [1, 2, 3, 0]])
                heading = Rotation.from_euler("z", ref0.as_euler("xyz")[2] - angles[2])
            if stamp - start >= seconds * 1e9:
                break
            tick = round((stamp - start) / 5e6)
            if last_emit is not None and tick <= last_emit:
                raise ValueError("duplicate servo time")
            if last_emit is not None and tick // DIV > last_emit // DIV + 1:
                raise ValueError("missed policy frame")
            last_emit = tick
            quat = (heading * Rotation.from_euler("xyz", angles)).as_quat()[
                [3, 0, 1, 2]
            ]
            fingers = None
            if "left_finger" in r and "right_finger" in r:
                fingers = vector(r["left_finger"] + r["right_finger"], 12)
            yield dict(
                seq=seq,
                source_ns=stamp,
                tick=tick,
                q=q,
                dq=dq,
                quat=quat,
                gyro=gyro,
                acc=acc.tolist(),
                raw_r5=raw,
                raw_imu=imu,
                reported_leg_velocity={
                    k: r[k]
                    for k in (
                        "left_leg_dq",
                        "right_leg_dq",
                        "vel_order",
                        "vel_source",
                        "vel_unit",
                        "vel_frame",
                    )
                    if k in r
                },
                actuator_feedback=None,
                applied_tau=None,
                actual_action=None,
                actual_target=None,
                applied_prev=None,
                feedback_kind="r5_position_only_dq_finite_difference",
                fingers=fingers,
            )


def emit_stream(items, sink=sys.stdout):
    # A slow PC must not create an unbounded queue, disk spool or delayed replay.
    buf = queue.Queue(maxsize=512)
    faults = []

    def writer():
        try:
            for item in iter(buf.get, None):
                sink.write(
                    json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n"
                )
            sink.flush()
        except Exception as exc:
            faults.append(exc)

    worker = threading.Thread(target=writer, daemon=True)
    worker.start()
    try:
        for item in items:
            if faults:
                raise faults[0]
            buf.put_nowait(item)
    finally:
        buf.put(None, timeout=2)
        worker.join(timeout=5)
    if worker.is_alive() or faults:
        raise IOError("log stream failed or stalled")


def rows(args):
    m, drives, session = bundle(args.bundle)
    motion = load_npz(args.bundle, m, args.case + ".npz")
    shadow = Shadow(session, drives, motion, args.stage)
    recorded = args.source == "replay"
    if recorded:
        trace = load_npz(args.bundle, m, args.case + ".trace.npz")
        source = replay(trace)
        if len(trace["action"]) != (m["cases"][args.case]["frames"] - 1) * DIV:
            raise ValueError("trace length")
    else:
        if args.pilot is None:
            raise ValueError("need --pilot")
        source = passive(
            motion, min(args.seconds, (len(motion["joint_pos"]) - 1) / 50), args.pilot
        )
    session.run(None, {"input": np.zeros((1, 1620), dtype=np.float32)})
    yield dict(
        kind="header",
        schema=1,
        mode=args.source,
        stage=args.stage,
        case=args.case,
        enabled=False,
        step=m["step"],
        train_sha=m["train_sha"],
        model=m["sha256"]["motion.onnx"],
        reference=m["sha256"][args.case + ".npz"],
        config=m["sha256"]["config.json"],
        body30=BODY30,
        body28=BODY28,
        policy_hz=50,
        servo_hz=200 if recorded else None,
        clock="sim_ns" if recorded else "publisher_unix_ns",
        prev_source="applied_sim" if recorded else "shadow_only",
        units="rad,rad/s,Nm,wxyz,body gyro rad/s,acc m/s^2; R5 deg/mm, finger feedback deg",
        finger_role="feedback_only_never_target",
        wall_ns=time.time_ns(),
    )
    begin = time.monotonic_ns()
    last_frame = -1
    count = 0
    us = []
    max_error = 0.0
    peak_tau = 0.0
    late = 0
    previous_ns = None
    for i, item in enumerate(source):
        tick = item.pop("tick", i)
        frame = tick // DIV
        if frame >= len(motion["joint_pos"]) - 1:
            break
        if recorded and args.pace:
            delay = begin + tick * 5000000 - time.monotonic_ns()
            if delay > 0:
                time.sleep(delay / 1e9)
            if time.monotonic_ns() - begin - tick * 5000000 > 5000000:
                late += 1
        if frame != last_frame:
            if frame != last_frame + 1:
                raise ValueError("motion discontinuity")
            shadow.tick = frame * DIV
        else:
            shadow.tick = frame * DIV + 1
        q, dq, quat, gyro, fingers, prev = (
            item.pop(k) for k in ("q", "dq", "quat", "gyro", "fingers", "applied_prev")
        )
        ts = time.monotonic_ns()
        proposal = shadow.update(q, dq, quat, gyro, prev, fingers)
        end = time.monotonic_ns()
        if frame != last_frame:
            us.append((end - ts) / 1000)
        last_frame = frame
        count += 1
        if recorded:
            max_error = max(
                max_error, float(np.max(abs(trace["action"][i] - proposal["action"])))
            )
            peak_tau = max(
                peak_tau,
                float(
                    np.max(
                        abs(
                            trace["limited"][i, [BODY30.index(k) for k in BODY28]]
                            - proposal["pd_limited"]
                        )
                    )
                ),
            )
        period = None if previous_ns is None else item["source_ns"] - previous_ns
        previous_ns = item["source_ns"]
        yield dict(
            kind="sample",
            period_ns=period,
            shadow_p=(
                drives.kp[BODY] * (np.asarray(proposal["target"])[BODY] - q[BODY])
            ).tolist(),
            shadow_d=(-drives.kd[BODY] * dq[BODY]).tolist(),
            tick=tick,
            **item,
            wall_ns=time.time_ns(),
            mono_ns=ts,
            done_ns=end,
            q=q.tolist(),
            dq=dq.tolist(),
            quat=quat.tolist(),
            gyro=gyro.tolist(),
            reference_q=motion["joint_pos"][frame].tolist(),
            reference_dq=motion["joint_vel"][frame].tolist(),
            reference_quat=motion["root_quat_w"][frame].tolist(),
            reference_root=motion["root_pos_w"][frame].tolist(),
            **proposal,
        )
    if not count:
        raise ValueError("no samples")
    if recorded and (
        count != len(trace["action"]) or max_error > 1e-4 or peak_tau > 0.01
    ):
        raise ValueError(("deployment parity failed", count, max_error, peak_tau))
    yield dict(
        kind="end",
        samples=count,
        frames=len(us),
        action_max_abs=max_error if recorded else None,
        pd_max_abs_nm=peak_tau if recorded else None,
        policy_us=np.percentile(us, [50, 95, 99, 100]).tolist(),
        late_ticks=late if recorded and args.pace else None,
        elapsed_s=(time.monotonic_ns() - begin) / 1e9,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument(
        "--case",
        choices=[
            "hold",
            "arm_probe",
            "standwalk",
            "standing",
            "reach",
            "walk",
            "down_fail",
        ],
        default="hold",
    )
    p.add_argument("--stage", choices=["upper", "lower", "full"], default="upper")
    p.add_argument("--source", choices=["replay", "passive8848"], default="replay")
    p.add_argument("--pilot", type=Path)
    p.add_argument("--seconds", type=float, default=10)
    p.add_argument("--pace", action="store_true")
    args = p.parse_args()
    if not 0 < args.seconds <= 60:
        raise ValueError("seconds")
    if not args.pace and args.source == "replay":
        for row in rows(args):
            print(json.dumps(row, allow_nan=False, separators=(",", ":")))
    else:
        emit_stream(rows(args))
