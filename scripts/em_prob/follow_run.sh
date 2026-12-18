#!/bin/bash
# Re-run an incremental analysis while a training run is in progress, then once more after it finishes.
# usage: follow_run.sh <run-dir> <command...>     (stops after the pass that follows <run-dir>/done.json)
run=$1; shift
until [ -f "$run/done.json" ]; do "$@"; sleep 120; done
"$@"
