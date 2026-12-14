#!/usr/bin/env bash
# Only ships tracked SuperSonic sources; no robot code, secrets, models, or working tree edits.
set -euo pipefail
cd "$(dirname "$0")/.."
sha=$(git rev-parse HEAD)
[[ -z $(git status --porcelain) ]] || { echo 'Commit changes first' >&2; exit 1; }
[[ $(git remote get-url origin) == *YiBoZhangCS/supersonic.git ]] || exit 1
root=/home/kepler/supersonic
# Fast-forward only the dedicated bare mirror. Never touch a live or dirty checkout.
ssh -o BatchMode=yes kepler "set -eu; umask 077; cd $root; test -d source.git || git init -q --bare source.git"
git push "kepler:$root/source.git" HEAD:refs/heads/main
ssh -o BatchMode=yes kepler "set -eu; umask 077; cd $root; test -d releases/$sha || git --git-dir=source.git worktree add -q --detach $root/releases/$sha $sha; test \"\$(git -C releases/$sha rev-parse HEAD)\" = $sha; test -z \"\$(git -C releases/$sha status --porcelain)\"; ln -s releases/$sha .next-\$\$; mv -Tf .next-\$\$ current; readlink current"
