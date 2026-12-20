#!/usr/bin/env bash
# Called only on the manually dispatched hosted Linux CPU job.
set -euo pipefail
umask 022

venv=${1:?regional venv}
work=${2:?regional inputs}
report=${3:?report directory}
build_only=${4:?explicit build_only flag}
stage=$(mktemp -d -t sceneworks-regional.XXXXXXXX)
trap 'sudo rm -rf -- "$stage"' EXIT
uid=$(id -u nobody)
gid=$(id -g nobody)

install -d -m 0755 "$stage/code"
install -m 0644 scripts/image_analysis/{regional.py,regional_assets.json} "$stage/code/"
sudo install -d -m 0750 -o "$uid" -g "$(id -g)" "$stage/output"
# Downloads use mode 0600. Give access to the scoring group only, and only
# to staged regional inputs. The runner home and checkout are never mounted.
sudo chgrp -R "$gid" "$work/regional"
chmod -R g+rX "$work/regional"
install -m 0644 "$work/regional_global_scores.json" "$stage/scores.json"

if ! command -v bwrap >/dev/null; then
  sudo apt-get update -qq
  sudo apt-get install -y --no-install-recommends bubblewrap
fi
# Bind the venv at /venv so the host runner's private ancestor directories
# are never traversed. System Python and shared libraries come from /usr.
# Start the worker without host IPC, process visibility, or network access.
sandbox=(
  sudo bwrap --die-with-parent --unshare-net --unshare-pid --unshare-ipc
  --clearenv --ro-bind /usr /usr
  --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64
  --dir /etc --ro-bind /etc/ld.so.cache /etc/ld.so.cache
  --proc /proc --dev /dev --tmpfs /tmp # dev-host: allow-path container path (sandbox tmpfs)
  --ro-bind "$venv" /venv --ro-bind "$stage/code" /app --dir /inputs
  --ro-bind "$work/regional" /inputs/regional
  --ro-bind "$stage/scores.json" /inputs/regional_global_scores.json
  --bind "$stage/output" /output --chdir /app
  --cap-add CAP_SETUID --cap-add CAP_SETGID
  -- /usr/bin/setpriv --reuid "$uid" --regid "$gid" --clear-groups --no-new-privs
  /usr/bin/env -i PATH=/usr/bin:/bin HOME=/output TMPDIR=/output USER=nobody
  GITHUB_ACTIONS=true GITHUB_EVENT_NAME=workflow_dispatch SCENEWORKS_IMAGE_ANALYSIS_OFFLINE=1
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
)
# Exercise the same identity, namespace and mounts before loading either
# checkpoint. namei identifies any inaccessible parent in a failure log.
"${sandbox[@]}" /usr/bin/namei -l /venv/bin/python /app/regional.py /inputs/regional/susy.pt /output
"${sandbox[@]}" /venv/bin/python /app/regional.py /inputs /output/regional-preflight.json --preflight-only
install -m 0644 "$stage/output/regional-preflight.json" "$report/regional-preflight.json"
case "$build_only" in true) exit 0 ;; false) ;; *) exit 2 ;; esac
"${sandbox[@]}" /venv/bin/python /app/regional.py /inputs /output/regional-report.json
test -f "$stage/output/regional-report.json" && test ! -L "$stage/output/regional-report.json"
install -m 0644 "$stage/output/regional-report.json" "$report/regional-report.json"
