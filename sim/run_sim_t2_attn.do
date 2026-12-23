# ==========================================================================
# run_sim_t2_attn.do - Uji bit-exact unit attention tahap 2 (rtl/tahap2/t2_attn.sv)
# Jalankan dari root repo SETELAH:
#   python kria/e2e/siapkan_uji_rtl_t2.py --out <folder> --semua --jenis ATTN
# Batch : vsim -c -do "set DAFTAR <folder>/daftar.txt; do sim/run_sim_t2_attn.do"
# ==========================================================================
if {![info exists DAFTAR]} { set DAFTAR daftar.txt }
if {[file exists work]} { vdel -lib work -all }
vlib work
vlog -sv rtl/tahap2/t2_attn.sv tb/tahap2/tb_t2_attn.sv
vsim -voptargs="+acc" work.tb_t2_attn +DAFTAR=$DAFTAR
run -all
quit -f
