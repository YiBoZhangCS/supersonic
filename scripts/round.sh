#!/usr/bin/env bash
# Run on the training host in a fixed clean checkout. Explicit GPU, data and output only.
set -euo pipefail
umask 077
: "${SS:?}" "${K2_XML:?}" "${CUDA_VISIBLE_DEVICES:?select an available GPU}" "${RUN_ID:?new run name}"
[[ $RUN_ID =~ ^rapid-[A-Za-z0-9_-]+$ && $CUDA_VISIBLE_DEVICES != *,* ]] || exit 2
[[ -z $(git status --porcelain) && $(git rev-parse --abbrev-ref HEAD) == HEAD ]] || exit 2
export PYTHONNOUSERSITE=1 WANDB_MODE=offline TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
py=/usr/local/anaconda3/envs/supermimic/bin/python
run=$SS/runs/$RUN_ID
exec 9>"$SS/logs/$RUN_ID.lock"; flock -n 9 || exit 3
if [[ ${1:-} == --resume ]]; then
  test -s "$run/resume.pt"; test -f "$run/config.json"
  if [[ -f $run/training.exit ]]; then mv -n "$run/training.exit" "$run/training-$(date +%s%N).exit"; fi
else
  test ! -e "$run"
fi
for arg in "$@"; do case "$arg" in --diagnostic|--profile*|--seed*|--asset*|--robot*) exit 2;; esac; done
log=$SS/logs/$RUN_ID-$(date +%s%N)
"$py" -u -m supersonic.train K2 "$SS/pack02" "$run" --asset "$K2_XML" --profile rapid "$@" >"$log.train" 2>&1 & train=$!
echo "$train" >"$log.pid"
trap 'kill -TERM "$train" 2>/dev/null || :' TERM INT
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
