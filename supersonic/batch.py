"""并行转换、逐条原子落盘，版本绑定与断点恢复。"""

import argparse
from collections import Counter
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
from .ik import convert, model
from .asset import SHA


def init(asset, raw, out):
    global M, RAW, OUT
    M, RAW, OUT = model(asset), raw, out


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def one(row):
    key = hashlib.sha256(row["path"].encode()).hexdigest()[:24]
    root = OUT / row["split"] / key[:2]
    root.mkdir(parents=True, exist_ok=True)
    dest = root / (key + ".npz")
    receipt = root / (key + ".json")
    if receipt.exists():
        record = json.loads(receipt.read_text())
        if record["faults"] or dest.exists():
            return record
    try:
        data, stats = convert(M, RAW / row["path"])
        if not stats["faults"]:
            tmp = dest.with_suffix(".part")
            with tmp.open("wb") as f:
                np.savez(f, **data)
            tmp.replace(dest)
    except (
        ValueError,
        KeyError,
        OSError,
        FloatingPointError,
        np.linalg.LinAlgError,
    ) as e:
        stats = dict(faults=["exception"], error=repr(e)[:300], frames=0)
    record = dict(
        **stats, name=row["name"], key=key, split=row["split"], category=row["category"]
    )
    write_json(receipt, record)
    return record


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    code = hashlib.sha256()
    for name in ("ik", "asset", "motion", "soma", "batch"):
        code.update(Path(__file__).with_name(name + ".py").read_bytes())
    identity = dict(
        asset=SHA,
        converter=code.hexdigest(),
        catalog=hashlib.sha256(args.catalog.read_bytes()).hexdigest(),
    )
    version = out / "version.json"
    if version.exists() and json.loads(version.read_text()) != identity:
        raise ValueError("use a new output directory")
    write_json(version, identity)
    with args.catalog.open() as f:
        rows = [r for r in map(json.loads, f) if r["status"] in ("train", "test")]
    rows.sort(key=lambda r: hashlib.sha256(r["name"].encode()).digest())
    if args.limit:
        rows = rows[: args.limit]
    good = Counter()
    frames = Counter()
    reasons = Counter()
    categories = Counter()
    started = time.monotonic()
    with (
        mp.get_context("spawn").Pool(
            args.workers, init, (args.asset, args.raw, out)
        ) as pool,
        (out / "results.partial").open("w") as log,
    ):
        for i, r in enumerate(pool.imap_unordered(one, rows, chunksize=4), 1):
            log.write(json.dumps(r, allow_nan=False) + "\n")
            reasons.update(r["faults"])
            if not r["faults"]:
                good[r["split"]] += 1
                frames[r["split"]] += r["frames"]
                categories[r["category"]] += 1
            if i % 250 == 0 or i == len(rows):
                log.flush()
                progress = dict(
                    total=len(rows),
                    processed=i,
                    accepted=good,
                    frames_50hz=frames,
                    hours=sum(frames.values()) / 180000,
                    rejected=i - sum(good.values()),
                    reasons=reasons,
                    categories=categories,
                    elapsed=time.monotonic() - started,
                )
                write_json(out / "progress.json", progress)
                print(i, good, reasons, round(progress["elapsed"], 1), flush=True)
    (out / "results.partial").replace(out / "results.jsonl")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for a in ("asset", "raw", "catalog", "out"):
        p.add_argument(a, type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int)
    run(p.parse_args())
