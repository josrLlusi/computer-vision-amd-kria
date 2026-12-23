# ==========================================================================
# run_sim_t2_mesin.do - Uji sistem mesin tahap 2 (program L6-22 penuh dari model DDR AXI)
# Jalankan dari root repo SETELAH:
#   python kria/e2e/buat_program_neck.py --out <folder>
# Batch : vsim -c -do "set DIR <folder>; do sim/run_sim_t2_mesin.do"
# ==========================================================================
if {![info exists DIR]} { set DIR . }
if {![info exists PR]} { set PR 75 }
if {[file exists work]} { vdel -lib work -all }
vlib work
vlog -sv rtl/tahap2/t2_conv.sv rtl/tahap2/t2_elt.sv rtl/tahap2/t2_attn.sv rtl/tahap2/t2_mesin.sv tb/tahap2/tb_t2_mesin.sv
vsim -voptargs="+acc" work.tb_t2_mesin +DIR=$DIR +PR=$PR
run -all
quit -f
