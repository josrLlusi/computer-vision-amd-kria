#!/usr/bin/env bash
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$D/../.." && pwd)
# Isolate simulator work libraries from the repository and all prior runs.
workdir=$(mktemp -d)
cd "$workdir"
cp "$D"/vectors/{*.hex,tb_cfg_int8.svh} .
mkdir -p "$D/rtl_results"
vlib work
vlog -sv +incdir+. "$R"/rtl/stream_fifo.sv "$R"/rtl/int8/{conv_kxk_int8,c3k2_int8,backbone_l0_l5_int8}.sv \
    "$R"/rtl/axis/{axis_unpack,axis_backbone_int8}.v "$R"/tb/int8/tb_axis_backbone_int8.sv "$D"/capture.sv \
    2>&1 | tee "$D/rtl_results/compile.log"
/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -k 2s 898s vsim -c -sv_seed 42 work.capture \
    +BUBBLE=20 +BACKPRESSURE=30 +FRAMES=2 -do 'onbreak {quit -f}; run -all; quit -f' \
    2>&1 | tee "$D/rtl_results/simulation.log"
cp input.txt L{0..5}.txt axis_L{4,5}.txt "$D/rtl_results/"
grep -q 'STATUS: LULUS' "$D/rtl_results/simulation.log"
grep -q 'Errors: 0, Warnings: 0' "$D/rtl_results/simulation.log"
