#!/usr/bin/env bash
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -k 2s 598s \
    "$D/../../.venv/bin/python" -B "$D/evaluate.py" "$@" 2>&1 | tee "$D/evaluation.log"
