#!/usr/bin/env bash
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
#
# Pushes the embeddings stack to try, one bug at a time. A stage is the newest
# commit of a bug.
#
#   2106167  models, perf                 the migration: llama.cpp against onnx
#   2106165  models, perf                 core types, against 2106167
#   2106164  tests, builds, models, perf  llamafile, and the whole stack
#
# Every stage pushes models with perf, for fidelity and perf at each checkpoint.
# They share one push for its shippable builds, so ml-models runs 3 times too.
# The tip also pushes tests, and builds with gtest. --full is needed for the
# Linux perf tasks, and caps --rebuild at 3. llama.cpp and onnx tasks of a push
# run on the same build, and onnx is the control between stages. PerfCompare
# lines up each backend across stages; embperf.py report compares the backends
# within a push.
#
# Only plain mach try pushes: nothing is added to a push afterwards. If you
# change a commit, push again the stages at or above it. Read perf with
# embperf.py ci and report, and everything on embqa.html.
#
# Usage: embqa.sh [--push] [--kinds K,...] [stage...]
#   --push   push; without it, print each selection and its size
#   --kinds  only these of tests, builds, models (models also runs perf), perf
#   stage    2106167, 2106165 and/or 2106164 (default: all three)
set -euo pipefail

TOP=$(git rev-parse --show-toplevel)
WORKTREE=/tmp/embqa-worktree
STAGES_IN_ORDER=(2106167 2106165 2106164)

TEST_PATHS=(
  toolkit/components/ml/tests
  browser/components/urlbar/tests/browser-ml
  security/sandbox/test
)
# Left out: variants for other features (trainhop, msix, vertical tabs, urlbar
# IPC, no-fission, Wayland), duplicate hardware (macOS VMs, Windows 10), and
# repeat/standalone, which test-verify already covers for the new tests.
TEST_QUERY="!android !verify-path !verify-wpt !verify-gpu !a11y-checks !trainhop !msix !-vt- !uipc !wayland !-vms !windows10 !nofis !repeat !standalone"
# Builds that compile the stack differently: every platform opt and debug,
# sanitizers, old toolchains, gcc and non-unified.
BUILD_QUERIES=(
  -q "^build- !components !samples !apk !bundle !fat-aar !reproduced !signing !enterprise !fuzzing !rusttests !ios !extensions !lite !plain !noopt !x11 !nightlyasrelease"
  -q "'gtest !wayland !windows10"
)
PERF_QUERIES=(-q "'ml-perf-embeddings-batch !wasm" -q "'semantichistory-perf !wasm")
MODEL_QUERIES=(-q "^test-linux2404-64-shippable/ | ^test-macosx1500-aarch64-shippable/ | ^test-windows11-64-25h2-shippable/ 'browser-chrome-ml-models !-cf")

PUSH=(--no-push)
STAGES=()
KINDS=",tests,builds,models,perf,"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --push) PUSH=() ;;
    --kinds) shift; KINDS=",${1:?--kinds needs a list},"; [[ $KINDS == *,models,* ]] && KINDS+="perf," ;;
    2106167 | 2106165 | 2106164) STAGES+=("$1") ;;
    *) echo "unknown argument: $1" >&2; exit 1 ;;
  esac
  shift
done
[[ ${#STAGES[@]} -eq 0 ]] && STAGES=("${STAGES_IN_ORDER[@]}")
DRY=$([[ ${#PUSH[@]} -gt 0 ]] && echo 1 || echo "")

BRANCH=$(git -C "$TOP" rev-parse HEAD)
newest() {
  git -C "$TOP" log -60 --format='%H %s' "$BRANCH" |
    awk -v s="$1" 'index($0, s) && !found { print $1; found = 1 }'
}

[[ -d "$WORKTREE" ]] || git -C "$TOP" worktree add --quiet --detach "$WORKTREE" "$BRANCH"
cd "$WORKTREE"
LOG="$WORKTREE/embqa-last.log"

# Pushes, or prints the selection size. Prints the Treeherder URL when pushing.
push() {
  local message=$1; shift
  echo "--- $message" >&2
  ./mach try fuzzy "$@" -m "$message" ${PUSH[@]+"${PUSH[@]}"} >"$LOG" 2>&1 || { cat "$LOG" >&2; return 1; }
  if [[ -n "$DRY" ]]; then
    sed -n '/"tasks"/,/\]/p' "$LOG" | grep -v '"tasks"' | grep -c '^ *"' | sed 's/$/ tasks/' >&2
  else
    grep -o 'https://treeherder[^ ]*' "$LOG" | head -1
  fi
}

want() { [[ $KINDS == *,$1,* ]]; }

for stage in "${STAGES[@]}"; do
  tip=$(newest "Bug $stage -")
  [[ -n "$tip" ]] || { echo "No commit for bug $stage in the last 60 commits." >&2; exit 1; }
  echo "=== Bug $stage, at $(git -C "$TOP" log -1 --format='%h %s' "$tip")"
  git switch --quiet --detach "$tip"
  prefix="embeddings stack up to bug $stage"
  if [[ "$stage" == 2106164 ]]; then
    if want tests; then push "$prefix: tests" "${TEST_PATHS[@]}" -q "$TEST_QUERY"; fi
    if want builds; then push "$prefix: builds" "${BUILD_QUERIES[@]}"; fi
  fi
  if want models; then
    push "$prefix: models, perf" --full "${MODEL_QUERIES[@]}" "${PERF_QUERIES[@]}" --rebuild 3
  elif want perf; then
    push "$prefix: perf" --full "${PERF_QUERIES[@]}" --rebuild 3
  fi
done
