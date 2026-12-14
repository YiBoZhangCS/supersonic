"""Read-only, loopback-only dashboard. Serve aggregate metrics and rendered videos only."""

import argparse
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import median

from .rapid import validate_report


def read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def status(root):
    run = root / "runs/k2-nominal-02"
    metrics = run / "metrics.jsonl"
    rows = [
        json.loads(line)
        for line in metrics.read_text().splitlines(keepends=True)
        if line.endswith("\n")
    ]
    cfg = read(run / "config.json")
    info = cfg["data"]
    arc = root / "archives/k2-nominal-02-230000"
    field = root / "field/230000"
    bundle = read(field / "manifest.json", {})
    cases = (
        bundle.get("cases", {})
        if bundle.get("train_sha") == cfg["sha"] and bundle.get("step") == 230000
        else {}
    )
    checkpoints = []
    movies = {}
    for path in sorted((root / "evals").glob("*/report.json"), reverse=True):
        sample = read(path)
        if not sample:
            continue
        first = sample[0]
        videos = []
        for row in sample:
            if "video" in row:
                url = "/video/" + path.parent.name + "/" + row["video"]
                if not re.fullmatch(r"/video/[a-zA-Z0-9_-]+/[a-f0-9]{24}\.mp4", url):
                    continue
                movies[url] = path.parent / row["video"]
                videos.append(dict(row, url=url))
        if path.parent.name == "formal02-230000" and cases:
            validate_report(sample, 230000, cfg["sha"])
            by_key = {row["key"]: row for row in sample}
            extra = []
            for k, label in [
                ("standing", "站立读报"),
                ("reach", "双腕前伸"),
                ("walk", "直行"),
                ("down_fail", "下探 · 跟踪失败"),
            ]:
                case = cases[k]
                name = case["video"]
                if (
                    not re.fullmatch(r"[a-f0-9]{24}\.mp4", name)
                    or name != case["key"] + ".mp4"
                    or not (field / name).is_file()
                ):
                    continue
                url = "/video/field-230000/" + name
                movies[url] = field / name
                extra.append(
                    dict(
                        by_key[case["key"]],
                        category=label,
                        url=url,
                        root_p95=case["root_xy_p95_m"],
                        outside=case["target_outside_fraction"],
                    )
                )
            videos = extra + videos
        checkpoints.append(
            dict(
                step=first["step"],
                diagnostic=first["diagnostic"],
                videos=videos,
                total=len(sample),
                complete=sum(r["reason"] == "motion_end" for r in sample),
                wrist_median=median(r["wrist_p95_m"] for r in sample),
                large_error=sum(r["wrist_p95_m"] > 0.5 for r in sample),
                return_mean=sum(r["normalized_physical_return"] for r in sample)
                / len(sample)
                if all("normalized_physical_return" in r for r in sample)
                else None,
                max_error=max(r["onnx_max_abs"] for r in sample),
            )
        )
    checkpoints.sort(key=lambda r: (r["diagnostic"], -r["step"]))
    gpu = root / "logs/formal02-gpu.csv"
    exit_file = root / "logs/formal02.exit"
    code = exit_file.read_text().strip() if exit_file.exists() else None
    paused = (
        code == "130"
        and (arc / "SHA256SUMS").is_file()
        and (arc / "resume.pt").is_file()
        and (arc / "actor-230000.pt").is_file()
        and read(arc / "config.json") == cfg
    )
    rapid = []
    for path in sorted((root / "runs").glob("rapid-*/evals/[0-9]*/report.json")):
        exp = path.parents[2]
        try:
            meta = read(exp / "config.json")
            report = read(path)
            step = int(path.parent.name)
            if meta["profile"] != "rapid" or step not in (10000, 20000, 30000, 40000):
                continue
            validate_report(report, step, meta["sha"])
            rapid.append(
                dict(
                    run=exp.name,
                    step=step,
                    complete=sum(r["reason"] == "motion_end" for r in report),
                    return_mean=sum(r["normalized_physical_return"] for r in report)
                    / len(report),
                    wrist_median=median(r["wrist_p95_m"] for r in report),
                )
            )
        except (ValueError, TypeError, KeyError, OSError):
            continue
    return dict(
        archived_step=230000 if paused else None,
        hold=cases.get("hold"),
        rapid=rapid,
        raw=read(root / "catalog-v2/catalog.json"),
        ik=read(root / "ik02/progress.json"),
        data=info,
        sha=cfg["sha"],
        metrics=rows,
        evals=checkpoints,
        gpu=gpu.read_text().splitlines()[-1].split(", ")[2:]
        if gpu.exists() and gpu.stat().st_size
        else [],
        age=round(time.time() - metrics.stat().st_mtime),
        exit=code,
    ), movies


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        key = self.path.split("?")[0]
        if key == "/":
            body = Path(__file__).with_name("demo.html").read_bytes()
            mime = "text/html; charset=utf-8"
        else:
            info, movies = status(self.server.root)
            if key == "/status":
                body = json.dumps(info, allow_nan=False).encode()
                mime = "application/json"
            elif key in movies:
                body = movies[key].read_bytes()
                mime = "video/mp4"
            else:
                return self.send_error(404)
        match = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        length = len(body)
        if match:
            start = int(match[1])
            end = min(int(match[2]) if match[2] else length - 1, length - 1)
            if start > end:
                return self.send_error(416)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{length}")
            body = body[start : end + 1]
        else:
            self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--port", type=int, default=8731)
    args = p.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.root = args.root
    server.serve_forever()
