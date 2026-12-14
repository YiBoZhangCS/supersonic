#!/usr/bin/env bash
# PC only. Does not include the MotorApi header or link vendor libraries.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PY:?PC python}" "${K2_XML:?local asset}"
tmp=$(mktemp -d); trap 'rm -f "$tmp/replay"; rmdir "$tmp"' EXIT
g++ -std=c++17 -Wall -Wextra -O2 -o "$tmp/replay" deploy/replay.cpp
"$PY" -B - "$1" "$K2_XML" <<'PY' | "$tmp/replay"
import json,sys
from pathlib import Path
from supersonic.asset import REST,xml
from supersonic.control import Drives
import mujoco as mj
p=Path(sys.argv[1]);d=json.loads((p/'config.json').read_text());dr=Drives(d['drives'])
m=mj.MjModel.from_xml_string(xml(Path(sys.argv[2])))
from supersonic.shadow import load_npz
manifest=json.loads((p/'manifest.json').read_text());x=load_npz(p,manifest,'standwalk.trace.npz')
print(len(x['qpos']))
for a in (REST,dr.scale,dr.kp,dr.kd,dr.cap,dr.stall,dr.speed,*m.jnt_range[1:].T): print(*a.tolist())
for row in zip(x['qpos'][:,7:],x['qvel'][:,6:],x['action'],x['limited'],strict=True):
 for a in row:print(*a.tolist())
PY
