#!/usr/bin/env bash
# Run on the PC. No service or drive initialization. The remote writes only to stdout.
set -euo pipefail
umask 077
source=${1:-replay}; stage=${2:-upper}; clip=${3:-hold}; dump=${4:-$HOME/research/runtime/supersonic/logs}
bundle=${BUNDLE_ID:-k2-230000}
[[ $bundle =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}$ ]] || exit 2
case "$source" in replay|passive8848) ;; *) exit 2;; esac
case "$stage" in upper|lower|full) ;; *) exit 2;; esac
case "$clip" in hold|arm_probe|standwalk) ;; *) exit 2;; esac
mkdir -p "$dump"
file="$dump/$(date +%Y%m%dT%H%M%S%N)-$source-$stage-$clip.jsonl.gz"
ssh -T -o ConnectTimeout=5 -o BatchMode=yes -o ServerAliveInterval=5 -o ServerAliveCountMax=2 kepler \
 "set -eu; cd /home/kepler/supersonic/current; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1; exec /home/kepler/miniconda3/envs/supersonic/bin/python -B -u -m supersonic.shadow /home/kepler/supersonic/artifacts/$bundle --pilot /home/kepler/pilot --source $source --stage $stage --case $clip --pace" \
 | gzip -1 >"$file.partial"
python3 - "$file.partial" "$source" "$stage" "$clip" <<'PY'
import sys,gzip,json
with gzip.open(sys.argv[1],'rt') as f:
 h=json.loads(next(f))
 if h['kind']!='header' or h['enabled'] is not False or [h['mode'],h['stage'],h['case']]!=sys.argv[2:]: raise ValueError('wrong source')
 n=0; last=None
 for line in f:
  r=json.loads(line)
  if r['kind']=='end': break
  if r['kind']!='sample' or (last and (r['seq']!=last['seq']+1 or r['source_ns']<=last['source_ns'])):raise ValueError('stream gap')
  last=r;n+=1
 if n==0 or r['kind']!='end' or r['samples']!=n or (h["mode"]=="replay" and n!=4*r["frames"]) or f.read():raise ValueError('incomplete log')
 print(r)
PY
mv -n "$file.partial" "$file";echo "$file"
