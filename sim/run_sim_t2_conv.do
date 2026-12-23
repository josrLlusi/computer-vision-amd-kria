# ==========================================================================
# run_sim_t2_conv.do - Uji bit-exact inti CONV tahap 2 (rtl/tahap2/t2_conv.sv)
# Jalankan dari root repo SETELAH:
#   python kria/e2e/siapkan_uji_rtl_t2.py --out <folder>
# Batch : vsim -c -do "set DAFTAR <folder>/daftar.txt; do sim/run_sim_t2_conv.do"
# ==========================================================================
if {![info exists DAFTAR]} { set DAFTAR daftar.txt }
if {![info exists GAP]} { set GAP 20 }
if {[file exists work]} { vdel -lib work -all }
vlib work
vlog -sv rtl/tahap2/t2_conv.sv tb/tahap2/tb_t2_conv.sv
vsim -voptargs="+acc" work.tb_t2_conv +DAFTAR=$DAFTAR +GAP=$GAP
run -all
quit -f
