#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
rt=$HOME/research/runtime/supersonic
export MPLCONFIGDIR="$rt/matplotlib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py="$rt/pc-env/bin/python"
case ${1:-} in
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
