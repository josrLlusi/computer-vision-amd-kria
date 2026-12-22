# ==========================================================================
# run_sim_axis.do - Simulasi axis_conv_kxk (AXI-Stream) di ModelSim/Questa
# Jalankan dari root repo SETELAH:
#   python scripts/ekstrak_uji_backbone.py --mode conv --kernel 3 --stride 2 --in-ch 3 --out-ch 16 --size 16
#   Batch : vsim -c -do sim/run_sim_axis.do
# Uji stres: ubah BUBBLE / BACKPRESSURE / FRAMES di bawah
# ==========================================================================
set BUBBLE       30
set BACKPRESSURE 30
set FRAMES       2

if {[file exists work]} {
    vdel -lib work -all
}
vlib work

vlog -sv +incdir+. rtl/conv_kxk.sv
vlog rtl/axis/axis_pack.v rtl/axis/axis_unpack.v rtl/axis/axis_conv_kxk.v
vlog -sv +incdir+. tb/tb_axis_conv.sv

vsim -voptargs="+acc" work.tb_axis_conv +BUBBLE=$BUBBLE +BACKPRESSURE=$BACKPRESSURE +FRAMES=$FRAMES

if {![batch_mode]} {
    view wave
    add wave /tb_axis_conv/clk /tb_axis_conv/rst_n
    add wave -divider "s_axis"
    add wave /tb_axis_conv/s_tvalid /tb_axis_conv/s_tready /tb_axis_conv/s_tlast
    add wave -radix hexadecimal /tb_axis_conv/s_tdata
    add wave -divider "m_axis"
    add wave /tb_axis_conv/m_tvalid /tb_axis_conv/m_tready /tb_axis_conv/m_tlast
    add wave -radix hexadecimal /tb_axis_conv/m_tdata
    add wave -radix unsigned /tb_axis_conv/rcv /tb_axis_conv/mis
}

run -all

if {![batch_mode]} {
    catch {wave zoom full}
} else {
    quit -f
}
