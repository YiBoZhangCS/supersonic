#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
rt=$HOME/research/runtime/supersonic
export MPLCONFIGDIR="$rt/matplotlib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py="$rt/pc-env/bin/python"
case ${1:-} in
  collect)
    shift
    (($#>0)) || exit 2
    mkdir -p "$rt/logs"
    for name in "$@"; do
      [[ $name =~ ^[0-9]{8}-[0-9]{6}-(inspect|lower|upper|mixed|policy)-[A-Za-z0-9]{6}$ ]] || exit 2
      dst="$rt/logs/$name"
      mkdir "$dst"
      scp -q "kepler:/home/kepler/supersonic/logs/$name/*" "$dst/"
      echo "$dst"
      for log in "$dst"/{capture.jsonl,capture.jsonl.partial,shadow.jsonl.gz}; do
        if [[ -s $log ]]; then "$py" -B -m deploy.gap "$log"; fi
      done
    done
    exit ;;
  observe)
    case ${2:-} in
      upper) stage=upper; clip=arm_probe ;;
      lower) stage=lower; clip=standwalk ;;
      whole) stage=full; clip=standwalk ;;
      *) exit 2 ;;
    esac
    export BUNDLE_ID=team-230000-v2
    exec bash scripts/capture_pc.sh passive8848 "$stage" "$clip" ;;
  calibrate) shift; exec "$py" -B -c 'from deploy.gap import calibrate; calibrate()' "$@" ;;
  analyze) shift; exec "$py" -B -m deploy.gap "$@" ;;
  *) exec "$py" -B -m deploy.supported "$@" ;;
esac
