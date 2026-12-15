#!/usr/bin/env bash
# Runs only on the controller, in a dedicated detached SuperSonic release.
set -euo pipefail
cd "$(dirname "$0")/.."
base=/home/kepler/supersonic
team=/home/kepler/zsx/kepler_tcp
sha=$(git rev-parse HEAD)
bundle=$base/artifacts/team-230000-v2
py=/home/kepler/miniconda3/envs/supersonic/bin/python
build=$base/build/$sha
[[ $PWD == "$base/releases/$sha" && $(id -un) == kepler && -z $(git status --porcelain) ]] || exit 2
umask 077
case ${1:-} in
 build)
    mkdir -p "$build"
    "$py" -B deploy/k2/build.py "$build"
    sha256sum "$build/probe" > "$build/checksum"
    exit ;;
 policy)
    mkdir -p "$base/logs"
    dir=$(mktemp -d "$base/logs/$(date +%Y%m%d-%H%M%S)-policy-XXXXXX")
    echo "$dir"
    echo "$sha policy" > "$dir/versions"
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1
    "$py" -B -u -m supersonic.shadow "$bundle" --pilot /home/kepler/pilot \
        --source passive8848 --case standwalk --stage full --seconds 7 \
        2>"$dir/controller.log" | gzip -1 > "$dir/shadow.jsonl.gz.partial"
    mv "$dir/shadow.jsonl.gz.partial" "$dir/shadow.jsonl.gz"
    echo "SHADOW ONLY $dir/shadow.jsonl.gz"
    exit ;;
 inspect) flag=--monitor ;;
 upper|lower|mixed) flag=--site-confirmed ;;
 *) echo "build | policy | inspect | lower | upper | mixed"; exit 2 ;;
esac
[[ $# == 1 && -t 0 && -t 1 ]] || exit 2
sha256sum --quiet -c "$build/checksum"
sha256sum --quiet -c deploy/k2/inputs.sha256 deploy/k2/libraries.sha256
printf '%s  %s\n' 66dc50d22763f3b93832fe1a12c9aa8a3ce5ebac39e2f366266f47f4e355f71f "$team/server/scripts/common.sh" | sha256sum -c --quiet -
source "$team/server/scripts/common.sh"
check_free() {
  if ! kepler_tcp_check_ethercat >/dev/null || [[ -n $(ss -Hltn '( sport = :9527 or sport = :9528 )') ]]; then
    echo '控制权冲突，不能热切换。由原操作员按现场流程退出。' >&2
    exit 3
  fi
}
check_free
if [[ $1 != inspect ]]; then
  echo "将使能 $1 测试组。确认悬吊、清场、独立急停可用、所选驱动历史故障已排除。"
  read -r -p "现场手动启动请输入 $1 > " answer
  [[ $answer == "$1" ]] || exit 2
fi
sudo -v
check_free
mkdir -p "$base/logs"
dir=$(mktemp -d "$base/logs/$(date +%Y%m%d-%H%M%S)-$1-XXXXXX")
echo "日志 $dir"
{ echo "$sha $1"; date -Ins; sha256sum "$build/probe" "$bundle"/{config.json,motion.onnx,manifest.json} deploy/k2/{inputs,libraries}.sha256; } > "$dir/versions"
cd "$dir"
# Keep the controlling TTY on stdin. No pipeline between sudo and the owner.
# The child handles signals and completes shutdown before we read its status.
trap ':' INT TERM HUP
rc=0
sudo -- "$build/probe" "$1" "$flag" > controller.log 2>&1 || rc=$?
tail -n 2 controller.log
echo "$dir"
if [[ $1 != inspect ]] && ! grep -q 'enabled=1 disabled_confirmed=1' controller.log; then
  echo '未确认下使能，按现场独立急停流程核实状态，勿继续。' >&2
  exit 4
fi
exit "$rc"
