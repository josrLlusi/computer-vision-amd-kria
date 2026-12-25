#!/usr/bin/env bash
# Optional independent synthesis check on the locally installed Intel tools.
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
T=$(mktemp -d)
cd "$T"
cat > shared.qsf <<EOF
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEMA5F31C6
set_global_assignment -name TOP_LEVEL_ENTITY shared_conv
set_global_assignment -name NUM_PARALLEL_PROCESSORS 2
set_global_assignment -name SYSTEMVERILOG_FILE "$R/rtl/shared/int8_mac8.sv"
set_global_assignment -name SYSTEMVERILOG_FILE "$R/rtl/shared/shared_conv.sv"
EOF
quartus_map shared --read_settings_files=on --write_settings_files=off > map.log 2>&1 || { tail -30 map.log; exit 1; }
cp shared.map.summary "$R/phase_3b/shared_engine/local_map.summary"
grep -E "Warning \(|Simple Dual Port|Analysis . Synthesis was successful" shared.map.rpt | head -60 > "$R/phase_3b/shared_engine/local_map_details.txt"
cat shared.map.summary
echo "Intermediate reports in $T"
