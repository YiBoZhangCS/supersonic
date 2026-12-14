#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
rt=$HOME/research/runtime/supersonic
export MPLCONFIGDIR="$rt/matplotlib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py="$rt/pc-env/bin/python"
case ${1:-} in
  analyze) shift; exec "$py" -B -m deploy.gap "$@" ;;
  *) exec "$py" -B -m deploy.supported "$@" ;;
esac
