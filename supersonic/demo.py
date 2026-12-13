"""Read-only, loopback-only dashboard. Serve aggregate metrics and rendered videos only."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import time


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
        checkpoints.append(
            dict(
                step=first["step"],
                diagnostic=first["diagnostic"],
                videos=videos,
                total=len(sample),
                complete=sum(r["reason"] == "motion_end" for r in sample),
                max_error=max(r["onnx_max_abs"] for r in sample),
            )
        )
    checkpoints.sort(key=lambda r: (r["diagnostic"], -r["step"]))
    gpu = root / "logs/formal02-gpu.csv"
    exit_file = root / "logs/formal02.exit"
    return dict(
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
        exit=exit_file.read_text().strip() if exit_file.exists() else None,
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
