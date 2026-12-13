"""建立不可变清单；在读取轨迹之前按演员和去镜像来源分组。"""

import argparse
import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

# SONIC filter_and_copy_bones_data + SuperMimic Appendix E. Literal, case insensitive.
EXCLUDE = (
    "bed bike chair climb com_up_50cm sitting step_on seat table _sit_ sit_ ladder "
    "crutch _ride_ scooter stepdown acrobatics_ box cartwheel fall_from handstand on_1m "
    "off_1m 230m jump_over_obstacle_ lift_crate_come_up_ jump_to_shoulder_roll kozak_dance "
    "stair monkey_jump safety_roll walking_on_edge push_obstacle jump_off_50cm look_over_fence"
).split()


def split(actor, origin):
    def test(key):
        return int(sha256(("ss-1213:" + key).encode()).hexdigest()[:8], 16) % 100 < 5

    if not actor or not origin:
        raise ValueError("missing grouping key")
    a, b = test("actor:" + actor), test("source:" + origin.lower().removesuffix("_m"))
    return ("test" if a else "train") if a == b else "cross"


def build(metadata, raw, out):
    out.mkdir(parents=True, exist_ok=False)
    counts, frames, filtered = Counter(), Counter(), Counter()
    seen, actors, sources = set(), set(), set()
    with metadata.open(newline="") as src, (out / "catalog.jsonl").open("w") as dst:
        for row in csv.DictReader(src):
            name = row["move_name"]
            path = Path(row["move_soma_uniform_path"])
            if (
                path.is_absolute()
                or ".." in path.parts
                or path.suffix != ".bvh"
                or path.stem != name
                or name in seen
            ):
                raise ValueError(str(path))
            seen.add(name)
            actor, origin = row["actor_uid"], row["take_org_name"]
            actors.add(actor)
            sources.add(origin)
            bucket = split(actor, origin)
            forbidden = next((k for k in EXCLUDE if k in name.lower()), None)
            reason = (
                "missing"
                if not (raw / path).is_file()
                else "keyword"
                if forbidden
                else bucket
            )
            if reason == "keyword":
                filtered[forbidden] += 1
            n = int(row["move_duration_frames"])
            counts[reason] += 1
            frames[reason] += n
            record = dict(
                name=name,
                path=str(path),
                actor=actor,
                origin=origin,
                split=bucket,
                frames=n,
                status=reason,
                category=row["category"],
            )
            dst.write(json.dumps(record, ensure_ascii=False) + "\n")
    report = dict(
        metadata_sha256=sha256(metadata.read_bytes()).hexdigest(),
        actors=len(actors),
        sources=len(sources),
        raw=len(seen),
        frames_120hz=sum(frames.values()),
        hours=sum(frames.values()) / 432000,
        counts=counts,
        frames=frames,
        keywords=filtered,
    )
    text = json.dumps(report, indent=2)
    (out / "catalog.json").write_text(text)
    print(text)
    if counts["missing"]:
        raise RuntimeError("incomplete extraction")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ["metadata", "raw", "out"]:
        p.add_argument(key, type=Path)
    build(**vars(p.parse_args()))
