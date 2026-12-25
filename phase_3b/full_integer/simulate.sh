#!/usr/bin/env bash
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$D/../.." && pwd)
cd "$(mktemp -d)"
for f in prog wgt par lut sig; do
    cmp "$D/head/$f.hex" "$R/phase_2a/golden/160/$f.hex"
    cp "$R/phase_2a/golden/160/$f.hex" .
done
cp "$D/head/act_init.hex" .
vlib work
vlog -sv "$R"/rtl/{ram_tdp,topk_sorter,conv_engine,det_post,yolo26_head_core}.v "$R"/tb/tb_head.v \
    2>&1 | tee "$D/head/compile.log"
/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -k 2s 898s vsim -c tb_head \
    -gLANES=16 -gLOGL=4 -gAAW=14 -gWAW=14 -gK=100 -gIW=7 -gOUTAW=10 \
    -gYXW=8 -gCW=7 -gPAW=11 -gPRW=8 -gLAW=13 -gBAW=12 \
    +actwords=9425 +boxwords=2100 +maxcyc=20000000 \
    -onfinish exit -do 'run -all; quit -f' 2>&1 | tee "$D/head/simulation.log"
grep -q 'Errors: 0, Warnings: 0' "$D/head/simulation.log"
cp act_dump.hex box_dump.hex rows.txt "$D/head/"
"$R/.venv/bin/python" -B "$R/py/check.py" "$D/head" | tee "$D/head/check.log"
