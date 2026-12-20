#!/bin/sh
# Points an agent session's Rust builds and temp files at this host's dev-host root:
# CARGO_TARGET_DIR becomes this worktree's sticky build slot and TMPDIR a per-session
# folder under t/ (AGENTS.md, "Host scratch and build folders").
#
#   session-env.sh claude    Claude Code SessionStart hook (.claude/settings.json): reads the
#                            hook JSON on stdin and appends the exports to $CLAUDE_ENV_FILE.
#   session-env.sh sh ID     Prints the exports for `eval`, keyed on session ID ID (the
#                            ~/.zshenv block for Codex sessions in AGENTS.md uses this).
#
# macOS only: Windows local builds enter through dev-host's disk budget instead.
# Never fails the session: when dev-host or its root is missing it says so (claude mode)
# and exports nothing, so builds fall back to <worktree>/target.
set -u

mode=${1:-}
case $mode in
  claude | sh) ;;
  *) echo "usage: $0 claude | sh SESSION_ID" >&2; exit 2 ;;
esac
[ "$(uname -s)" = Darwin ] || exit 0

say() { [ "$mode" = claude ] && echo "dev-host: $*"; return 0; }

worktree=$(git -C "${CLAUDE_PROJECT_DIR:-$PWD}" rev-parse --show-toplevel 2>/dev/null) || exit 0
if [ -n "${CARGO_TARGET_DIR:-}" ]; then
  say "CARGO_TARGET_DIR is already set ($CARGO_TARGET_DIR); left unchanged."
  exit 0
fi

if [ "$mode" = claude ]; then
  session=$(sed -n 's/.*"session_id"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)
else
  # Codex starts every command in a new shell, so remember this session's answer, including
  # "nothing", and run the checks once per session and worktree instead of once per command.
  session=${2:-}
  key=$(printf '%s %s' "$session" "$worktree" | cksum | cut -d ' ' -f 1)
  cache="${TMPDIR:-/tmp}/dev-host-session-env-$key"
  if [ -f "$cache" ]; then
    cat "$cache"
    exit 0
  fi
fi

# Prints the exports (sh mode), remembers them, and ends; with no exports, says why (claude mode).
finish() {
  if [ "$mode" = sh ]; then
    printf '%s' "$1" >"$cache" 2>/dev/null
    printf '%s' "$1"
  fi
  exit 0
}
fallback() {
  say "$1, so Rust builds in this session go to $worktree/target${2:+: $2}"
  finish ""
}
# Runs a command for at most $1 seconds: `dev-host env` waits on the slot lock, which the
# daily cleanup holds while it deletes a slot.
limit() {
  if [ -x /usr/bin/perl ]; then /usr/bin/perl -e 'alarm shift; exec @ARGV or exit 127' "$@"; else shift; "$@"; fi
}

dev_host=$(command -v dev-host 2>/dev/null || echo "$HOME/.local/bin/dev-host")  # dev-host: allow-path dev-host's install location when PATH lacks it
[ -x "$dev_host" ] || fallback "not installed"
problem=$("$dev_host" check 2>&1) || fallback "check failed" "$problem"
# A sandbox that can't write the root (Codex workspace-write) fails here.
out=$(limit 4 "$dev_host" env --format sh --project sceneworks --worktree "$worktree" \
  ${session:+--session "$session"} 2>&1) || fallback "env failed or took over 4 s" "$out"
exports=$(printf '%s\n' "$out" | grep '^export ')
[ -n "$exports" ] || fallback "env printed no exports" "$out"

if [ "$mode" = sh ]; then
  finish "$exports
"
elif [ -n "${CLAUDE_ENV_FILE:-}" ]; then
  printf '%s\n' "$exports" >>"$CLAUDE_ENV_FILE"
  say "Rust builds go to this worktree's build slot (CARGO_TARGET_DIR) and temp files to TMPDIR, both under ${DEV_HOST_ROOT:-the dev-host root}."
else
  say "this Claude Code has no CLAUDE_ENV_FILE; before cargo run: eval \"\$(dev-host env --project sceneworks --worktree '$worktree')\""
fi
