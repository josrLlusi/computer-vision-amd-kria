#!/usr/bin/env bash
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
D="$R/phase_3b/shared_engine"
T=$(mktemp -d)
echo "Temporary vectors and simulator library in $T"
cd "$T"
"$R/.venv/bin/python" -B "$R/tb/shared/vectors.py"
vlib work
vlog -sv "$R"/rtl/shared/{int8_mac8,shared_conv}.sv "$R/tb/shared/tb_shared.sv" 2>&1 | tee "$D/compile.log"
/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -k 2 898 vsim -c tb_shared -onfinish exit \
    -do 'run -all; quit -f' 2>&1 | tee "$D/simulation.log"
grep -q 'ALL_PASS' "$D/simulation.log"
cp runs.csv vectors.json "$D/"
"$R/.venv/bin/python" -B "$R/tb/shared/check_results.py"
