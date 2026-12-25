# ==========================================================================
# run_sim_int8.do - Simulasi jalur INT8 (conv / c3k2 / backbone L0-L5) di ModelSim/Questa
# Jalankan dari root repo SETELAH: python scripts/int8/ekstrak_uji_int8.py ...
#   Batch : vsim -c -do sim/run_sim_int8.do
# Uji stres: ubah BUBBLE / BACKPRESSURE / FRAMES di bawah
# ==========================================================================
set BUBBLE       20
set BACKPRESSURE 20
set FRAMES       2

if {[file exists work]} {
    vdel -lib work -all
}
vlib work

vlog -sv +incdir+. rtl/stream_fifo.sv rtl/int8/conv_kxk_int8.sv rtl/int8/c3k2_int8.sv rtl/int8/backbone_l0_l5_int8.sv
vlog -sv +incdir+. tb/int8/tb_int8.sv

vsim -voptargs="+acc" work.tb_int8 +BUBBLE=$BUBBLE +BACKPRESSURE=$BACKPRESSURE +FRAMES=$FRAMES

if {![batch_mode]} {
    view wave
    add wave /tb_int8/clk /tb_int8/rst_n
    add wave /tb_int8/in_valid /tb_int8/in_ready
    add wave -radix hexadecimal /tb_int8/in_data
    add wave /tb_int8/out_valid /tb_int8/out_ready
    add wave -radix hexadecimal /tb_int8/out_data
    add wave -radix unsigned /tb_int8/o1_beats /tb_int8/o1_mis /tb_int8/o2_beats /tb_int8/o2_mis
}

run -all

if {![batch_mode]} {
    catch {wave zoom full}
} else {
    quit -f
}
