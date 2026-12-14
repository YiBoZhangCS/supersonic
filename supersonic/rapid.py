"""Budget and restart-safe evaluation queue. Does not import torch or touch the GPU."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROFILES = {"full": (320000, 5000, 250000), "rapid": (40000, 10000, 31250)}
CORPUS = "72b3b38a17a1792f9563953347d21c04151dd4a24ac60f595096b607618c0495"


def validate(meta):
    if (
        meta["diagnostic"]
        or meta["sha256"] != CORPUS
        or (meta["train"], meta["test"], meta["frames"]) != (96002, 337, 33760270)
    ):
        raise ValueError("rapid requires the complete frozen pack02")


def validate_report(rows, step, sha):
    if (
        len(rows) != 337
        or len({r["key"] for r in rows}) != 337
        or sum(r["reference_frames"] for r in rows) != 111537
        or any(
            r["diagnostic"]
            or r["step"] != step
            or r["source"] != sha
            or "normalized_physical_return" not in r
            for r in rows
        )
    ):
        raise ValueError("incomplete or incompatible held-out report")


def queue(root, run, asset, watch):
    run = run.resolve()
    root = root.resolve()
    cfg = json.loads((run / "config.json").read_text())
    validate(cfg["data"])
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if (
        cfg.get("profile") != "rapid"
        or cfg["sha"] != sha
        or cfg["cfg"]["max_iterations"] != 40000
        or json.loads((root / "pack02/manifest.json").read_text()) != cfg["data"]
    ):
        raise ValueError("wrong run, worktree or corpus")
    dest = run / "evals"
    dest.mkdir(exist_ok=True)
    import fcntl

    with (dest / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for step in range(10000, 40001, 10000):
            actor = run / f"actor-{step:06}.pt"
            out = dest / f"{step:06}"
            while not actor.is_file():
                if (
                    not watch
                    or (run / "training.exit").exists()
                    or (run / "paused.json").exists()
                ):
                    return
                time.sleep(15)
            if not (out / "report.json").exists():
                tmp = dest / (out.name + ".partial-" + str(time.time_ns()))
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES="",
                    OMP_NUM_THREADS="2",
                    OPENBLAS_NUM_THREADS="1",
                    TORCH_COMPILE_DISABLE="1",
                    PYTHONNOUSERSITE="1",
                )
                with tmp.with_suffix(tmp.suffix + ".log").open("x") as f:
                    subprocess.run(
                        [
                            sys.executable,
                            "-u",
                            "-m",
                            "supersonic.rollout",
                            str(root),
                            str(asset),
                            str(actor),
                            str(tmp),
                            "--physical-return",
                            "--videos",
                            "0",
                        ],
                        env=env,
                        check=True,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                    )
                validate_report(
                    json.loads((tmp / "report.json").read_text()), step, sha
                )
                tmp.rename(out)
            rows = json.loads((out / "report.json").read_text())
            validate_report(rows, step, sha)
            print(
                step,
                len(rows),
                sum(r["reason"] == "motion_end" for r in rows),
                sum(r["normalized_physical_return"] for r in rows) / len(rows),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "run", "asset"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--watch", action="store_true")
    queue(**vars(parser.parse_args()))
