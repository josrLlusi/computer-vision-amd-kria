# ==========================================================================
# run_sim_t2_elt.do - Uji bit-exact unit ADD/MAXPOOL5 tahap 2 (rtl/tahap2/t2_elt.sv)
# Jalankan dari root repo SETELAH:
#   python kria/e2e/siapkan_uji_rtl_t2.py --out <folder> --semua --jenis ADD MAXPOOL5
# Batch : vsim -c -do "set DAFTAR <folder>/daftar.txt; do sim/run_sim_t2_elt.do"
# ==========================================================================
if {![info exists DAFTAR]} { set DAFTAR daftar.txt }
if {[file exists work]} { vdel -lib work -all }
vlib work
vlog -sv rtl/tahap2/t2_elt.sv tb/tahap2/tb_t2_elt.sv
vsim -voptargs="+acc" work.tb_t2_elt +DAFTAR=$DAFTAR
run -all
quit -f
