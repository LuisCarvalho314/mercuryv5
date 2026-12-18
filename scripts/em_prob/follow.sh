#!/bin/bash
# Re-run an incremental analysis until its final target file exists (picks up new checkpoints as training proceeds).
# usage: follow.sh <final-file> <command...>
final=$1; shift
until [ -f "$final" ]; do "$@"; [ -f "$final" ] || sleep 120; done
