"""Build a private foreground runner against the installed zsx sources, never edit them."""

import argparse
import hashlib
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAM = "home/kepler/zsx/kepler_tcp"


def build(root, out, objects):
    checks = (HERE / "inputs.sha256").read_text()
    if not objects:
        checks += (HERE / "libraries.sha256").read_text()
    for line in checks.splitlines():
        digest, name = line.split()
        if hashlib.sha256((root / name.lstrip("/")).read_bytes()).hexdigest() != digest:
            raise ValueError("changed controller dependency " + name)
    out.mkdir(parents=True, exist_ok=True)
    base = root / TEAM
    # Only insert observers into a copy of the pinned PD header. No gain,
    # geometry, torque conversion or actuator write is replaced.
    s = (base / "server/leg_cst_host_pd.h").read_text()
    for anchor, observer in [
        (
            "tau_nm *= static_cast<double>(tau_sign[i]);",
            "probe::pd(left_side,i,q_des,q_j,dq_j,cfg.joint_kp[i],cfg.joint_kd[i],cfg.effort_scale,tau_nm);",
        ),
        (
            "tau_p *= static_cast<double>(tau_sign[4]);",
            """probe::pd(left_side,4,ankle_refs.th_p,q_act.first,dqp,cfg.joint_kp[4],cfg.joint_kd[4],cfg.effort_scale,tau_p);
        probe::pd(left_side,5,ankle_refs.th_r,q_act.second,dqr,cfg.joint_kp[5],cfg.joint_kd[5],cfg.effort_scale,tau_r);""",
        ),
        (
            "tau_nm = std::clamp(tau_nm, -lim, lim);",
            "probe::limit(left_side,i,std::clamp(tau_nm,-lim,lim),lim);",
        ),
        (
            "tau_p = std::clamp(tau_p, -lim, lim);",
            """probe::limit(left_side,4,std::clamp(tau_p,-lim,lim),lim);
        probe::limit(left_side,5,std::clamp(tau_r,-lim,lim),lim);""",
        ),
    ]:
        if s.count(anchor) != 1:
            raise ValueError(anchor)
        s = s.replace(anchor, observer + "\n        " + anchor)
    (out / "leg_cst_host_pd.h").write_text(s)
    # Compiler searches this directory first for the instrumented header.
    src = base / "server/upper_body_tcp_server.cpp"
    (out / "stream.inc").write_bytes(src.read_bytes())
    flags = [
        "g++",
        "-std=gnu++17",
        "-O2",
        "-pthread",
        "-ffunction-sections",
        "-fdata-sections",
        "-DKEPLER_TCP_WITH_RUCKIG=1",
    ]
    for d in (
        out,
        base / "server",
        base / "motor_dojo_v2",
        root / "opt/kpl/include",
        root / "opt/ros/humble/include",
        root / "usr/include",
    ):
        flags.extend(["-I", str(d)])
    objs = []
    for cpp in (HERE / "probe.cpp", base / "motor_dojo_v2/ethercat_master.cpp"):
        obj = out / (cpp.stem + ".o")
        subprocess.run([*flags, "-c", cpp, "-o", obj], check=True)
        objs.append(obj)
    if not objects:
        lib = root / "opt/ros/humble/lib/x86_64-linux-gnu"
        subprocess.run(
            [
                "g++",
                "-Wl,--gc-sections,--wrap=ecrt_domain_state",
                *objs,
                "-pthread",
                "-lrt",
                root / "opt/kpl/lib/libSharedMemory.a",
                lib / "libruckig.so",
                root / "usr/lib/x86_64-linux-gnu/libethercat.so",
                "-Wl,-rpath,/opt/ros/humble/lib/x86_64-linux-gnu",
                "-o",
                out / "probe",
            ],
            check=True,
        )
    print("verified", len(checks.splitlines()), "inputs, built", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--root", type=Path, default=Path("/"))
    p.add_argument("--objects", action="store_true")
    a = p.parse_args()
    build(a.root, a.output.resolve(), a.objects)
