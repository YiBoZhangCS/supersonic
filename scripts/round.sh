#!/usr/bin/env bash
# Run on the training host in a fixed clean checkout. Explicit GPU, data and output only.
set -euo pipefail
umask 077
: "${SS:?}" "${K2_XML:?}" "${CUDA_VISIBLE_DEVICES:?select an available GPU}" "${RUN_ID:?new run name}"
[[ $RUN_ID =~ ^rapid-[A-Za-z0-9_-]+$ && $CUDA_VISIBLE_DEVICES =~ ^[0-9]+$ ]] || exit 2
[[ -z $(git status --porcelain) && $(git rev-parse --abbrev-ref HEAD) == HEAD ]] || exit 2
export PYTHONNOUSERSITE=1 WANDB_MODE=offline TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
py=/usr/local/anaconda3/envs/supermimic/bin/python
run=$SS/runs/$RUN_ID
exec 9>"$SS/logs/$RUN_ID.lock"; flock -n 9 || exit 3
test -f "$K2_XML" && test -s "$SS/pack02/manifest.json" || exit 2
# A free GPU is necessary but not sufficient: the operator selects a permitted slot.
clients=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)
[[ -z $clients ]] || { echo 'Selected GPU is occupied' >&2; exit 3; }
args=("$@")
if [[ ${1:-} == --resume ]]; then shift; [[ ${1:-} != --warm-actor ]] || exit 2; fi
while (($#)); do
  case $1 in --calibration|--warm-actor) [[ $# -ge 2 && -s $2 ]] || exit 2; shift 2;; *) exit 2;; esac
done
set -- "${args[@]}"
if [[ ${1:-} == --resume ]]; then
  test -s "$run/resume.pt"; test -f "$run/config.json"
  if [[ -f $run/training.exit ]]; then mv -n "$run/training.exit" "$run/training-$(date +%s%N).exit"; fi
else
  test ! -e "$run"
fi
log=$SS/logs/$RUN_ID-$(date +%s%N)
"$py" -u -m supersonic.train K2 "$SS/pack02" "$run" --asset "$K2_XML" --profile rapid "$@" >"$log.train" 2>&1 & train=$!
echo "$train" >"$log.pid"
(while kill -0 "$train" 2>/dev/null; do
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,uuid,memory.used,utilization.gpu,power.draw --format=csv,noheader,nounits || break
  sleep 30
done) >"$log.gpu.csv" 9>&- & monitor=$!
trap 'if jobs -pr | grep -qx "$monitor"; then kill "$monitor" 2>/dev/null || :; fi' EXIT
trap 'if jobs -pr | grep -qx "$train"; then kill -TERM "$train" 2>/dev/null || :; fi' TERM INT
while [[ ! -s $run/config.json ]] || [[ -f $run/paused.json ]]; do kill -0 "$train" 2>/dev/null || break; sleep 2; done
worker=''
if [[ -s $run/config.json ]]; then
 CUDA_VISIBLE_DEVICES='' nice -n 10 "$py" -u -m supersonic.rapid "$SS" "$run" "$K2_XML" --watch >"$log.eval" 2>&1 & worker=$!
fi
set +e
while :; do wait "$train"; rc=$?; kill -0 "$train" 2>/dev/null || break; done
echo "$rc" >"$run/training.exit" 2>/dev/null || echo "$rc" >"$log.exit"
if [[ -n $worker ]]; then wait "$worker"; erc=$?; echo "$erc" >"$log.eval.exit"; if [[ $rc == 0 ]]; then rc=$erc; fi; fi
exit "$rc"
