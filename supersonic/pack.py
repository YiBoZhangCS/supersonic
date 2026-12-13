"""Stream validated clips into the upstream MotionLoader directory schema."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from .asset import BODY30
from .motion import FPS, FIELDS


def pack(src, dst, catalog, diagnostic=False):
    results = src / ("results.partial" if diagnostic else "results.jsonl")
    version = json.loads((src / "version.json").read_text())
    if version["catalog"] != sha256(catalog.read_bytes()).hexdigest():
        raise ValueError("catalog hash")
    with catalog.open() as f:
        rows = {
            r["name"]: r for r in map(json.loads, f) if r["status"] in ("train", "test")
        }
    with results.open() as f:
        records = []
        for line in f:
            if not line.endswith("\n"):
                break
            records.append(json.loads(line))
            if diagnostic and len(records) == 1000:
                break
    if not diagnostic and (
        len(rows) != len(records) or {r["name"] for r in records} != set(rows)
    ):
        raise ValueError("incomplete batch")
    train = [r for r in records if r["split"] == "train" and not r["faults"]]
    test = [r for r in records if r["split"] == "test" and not r["faults"]]
    for group in ["actor", "origin"]:

        def keys(records):
            return {rows[r["name"]][group].lower().removesuffix("_m") for r in records}

        if keys(train) & keys(test):
            raise ValueError(f"leak: {group}")
    train.sort(key=lambda r: r["key"])
    dst.mkdir(parents=True, exist_ok=False)
    ends = np.cumsum([r["frames"] for r in train])
    total = int(ends[-1])
    arrays = {
        k: np.lib.format.open_memmap(
            dst / (k + ".npy"), mode="w+", dtype=np.float32, shape=(total, width)
        )
        for k, width in zip(FIELDS, (3, 4, 3, 3, 30, 30), strict=True)
    }
    offset = 0
    digest = sha256()
    for i, r in enumerate(train):
        row = rows[r["name"]]
        key = r["key"]
        if (
            row["status"] != "train"
            or sha256(row["path"].encode()).hexdigest()[:24] != key
        ):
            raise ValueError(key)
        path = src / "train" / key[:2] / (key + ".npz")
        with np.load(path) as x:
            if tuple(x["joint_names"]) != BODY30 or x["fps"].item() != FPS:
                raise ValueError(key)
            digest.update(key.encode())
            for k, a in arrays.items():
                v = x[k]
                if v.shape != (r["frames"], a.shape[1]) or not np.isfinite(v).all():
                    raise ValueError(key)
                a[offset : ends[i]] = v
                digest.update(v.tobytes())
        offset = ends[i]
        if (i + 1) % 5000 == 0:
            print(i + 1, len(train), flush=True)
    for a in arrays.values():
        a.flush()
    np.save(dst / "motion_ends.npy", ends)
    np.save(dst / "fps.npy", FPS)
    (dst / "joint_names.json").write_text(json.dumps(BODY30))
    (dst / "motion_names.json").write_text(json.dumps([r["key"] for r in train]))
    info = dict(
        version=version,
        diagnostic=diagnostic,
        train=len(train),
        test=len(test),
        frames=total,
        hours=total / FPS / 3600,
        sha256=digest.hexdigest(),
        coverage=Counter(r["category"] for r in train),
    )
    (dst / "manifest.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("src", "dst", "catalog"):
        p.add_argument(name, type=Path)
    p.add_argument("--diagnostic", action="store_true")
    pack(**vars(p.parse_args()))
