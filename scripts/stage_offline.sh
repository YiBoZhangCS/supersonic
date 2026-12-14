#!/usr/bin/env bash
# On PC, ship only approved team replay fixtures, config and ONNX; no real I/O.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PY:?PC python}"
id=${2:?new bundle id}
[[ $id =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}$ ]] || exit 2
"$PY" -B - "$1" <<'PY'
from supersonic.control import bundle
from supersonic.shadow import load_npz
from pathlib import Path
import sys
p=Path(sys.argv[1]); m,_,_=bundle(p)
for name in ('hold','arm_probe','standwalk'):
 for suffix in ('.npz','.trace.npz'):load_npz(p,m,name+suffix)
for f in ('manifest.json','motion.onnx','config.json','hold.npz','arm_probe.npz','arm_probe.trace.npz','standwalk.npz','hold.trace.npz','standwalk.trace.npz'):
 if (p/f).is_symlink() or not (p/f).is_file():raise ValueError(f)
PY
tar -C "$1" -cf - manifest.json motion.onnx config.json hold.npz arm_probe.npz arm_probe.trace.npz standwalk.npz hold.trace.npz standwalk.trace.npz |
 ssh -o BatchMode=yes -o ConnectTimeout=5 -T kepler "set -eu; umask 077; cd /home/kepler/supersonic/artifacts; test ! -e '$id'; tmp=\$(mktemp -d .staging-XXXXXXXX); tar --no-same-owner -xf - -C \"\$tmp\"; cd /home/kepler/supersonic/current; export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; for c in hold arm_probe standwalk; do /home/kepler/miniconda3/envs/supersonic/bin/python -B -m supersonic.shadow /home/kepler/supersonic/artifacts/\$tmp --case \$c --stage full >/dev/null; done; cd /home/kepler/supersonic/artifacts; mv -Tn \"\$tmp\" '$id'; test ! -d \"\$tmp\""
