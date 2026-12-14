#!/usr/bin/env bash
# PC -> pinned simulation environment. Refuse to transmit hardware logs.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
: "${PY:?PC python}"
log=${1:?full replay JSONL.gz}; field=${2:-230000}
[[ $field =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$ ]] || exit 2
sha=$(git rev-parse HEAD)
[[ -z $(git status --porcelain) ]] || exit 2
key=$("$PY" -B - "$log" <<'PY'
import gzip,json,hashlib,sys
from pathlib import Path
p=Path(sys.argv[1])
if not p.name.endswith('.jsonl.gz'):raise ValueError('incomplete file')
with gzip.open(p,'rt') as f:
 h=json.loads(next(f));n=0
 if h['kind']!='header' or h['mode']!='replay' or h['enabled'] is not False or h['case'] not in ('hold','arm_probe','standwalk'):raise ValueError('only simulation logs are eligible')
 for line in f:
  r=json.loads(line)
  if r['kind']=='end':break
  if r['kind']!='sample' or r['raw_r5'] is not None or r['feedback_kind']!='simulation_pre_step_actuator_force' or r['seq']!=n:raise ValueError('not a contiguous simulation log')
  n+=1
 if not n or r['kind']!='end' or r['samples']!=n or f.read():raise ValueError('missing footer')
print(hashlib.sha256(p.read_bytes()).hexdigest())
PY
)
out=${log%.jsonl.gz}-$sha.compare.json
[[ ! -e $out ]] || { echo "Already exists: $out" >&2; exit 3; }
ssh -o BatchMode=yes -T server-zhe "set -euo pipefail; umask 077
 cd ~/research/runtime/supersonic-$sha
 test \"\$(git rev-parse HEAD)\" = $sha; test -z \"\$(git status --porcelain)\"
 export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONNOUSERSITE=1
 base=/data3/zhangyibo/supersonic/field
 dst=\$base/pc-replay/$key; mkdir -p \"\$dst\"
 exec 9>\"\$dst/run.lock\"; flock -n 9
 tmp=\$(mktemp \"\$dst/.input-XXXXXXXX\"); cat >\"\$tmp\"; echo '$key  '\"\$tmp\" | sha256sum -c - >&2
 if test -f \"\$dst/input.jsonl.gz\"; then cmp \"\$tmp\" \"\$dst/input.jsonl.gz\"; rm \"\$tmp\"; else mv \"\$tmp\" \"\$dst/input.jsonl.gz\"; fi
 report=\$dst/$field-$sha.json
 if ! test -s \"\$report\"; then
   /usr/local/anaconda3/envs/supermimic/bin/python -B -m supersonic.compare \"\$dst/input.jsonl.gz\" \"\$base/$field/config.json\" \"\$HOME/research/runtime/legacy/Psi0-subtree-20261203/rl_model/resources/models/full_body/1230-URDF-version-fixed.xml\" >\"\$report.partial\"
   mv \"\$report.partial\" \"\$report\"
 fi
 cat \"\$report\"" <"$log" >"$out.partial"
"$PY" -B - "$out.partial" "$key" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
if r['input_sha256']!=sys.argv[2] or r['mode']!='replay' or r['engine']!='4.0.1':raise ValueError('wrong origin or engine')
print('ticks:',r['samples'],'same-target RMSE [rad, rad/s, Nm]:',*(r[k]['rmse'] for k in ('position_rad','velocity_rad_s','command_nm')))
PY
mv -n "$out.partial" "$out"; echo "$out"
