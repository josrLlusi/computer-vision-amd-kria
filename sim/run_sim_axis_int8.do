# ==========================================================================
# run_sim_axis_int8.do - Simulasi axis_backbone_int8 (backbone INT8 + AXI-Stream)
# Jalankan dari root repo SETELAH:
#   python scripts/int8/ekstrak_uji_int8.py --mode chain --yolo yolo26n.pt --image assets/gambar_tes.jpeg --size 64
#   Batch : vsim -c -do sim/run_sim_axis_int8.do
# ==========================================================================
set BUBBLE       20
set BACKPRESSURE 30
set FRAMES       2

if {[file exists work]} {
    vdel -lib work -all
}
vlib work

vlog -sv +incdir+. rtl/stream_fifo.sv rtl/int8/conv_kxk_int8.sv rtl/int8/c3k2_int8.sv rtl/int8/backbone_l0_l5_int8.sv
vlog rtl/axis/axis_unpack.v rtl/axis/axis_backbone_int8.v
vlog -sv +incdir+. tb/int8/tb_axis_backbone_int8.sv

vsim -voptargs="+acc" work.tb_axis_backbone_int8 +BUBBLE=$BUBBLE +BACKPRESSURE=$BACKPRESSURE +FRAMES=$FRAMES

if {![batch_mode]} {
    view wave
    add wave /tb_axis_backbone_int8/clk /tb_axis_backbone_int8/rst_n
    add wave /tb_axis_backbone_int8/s_tvalid /tb_axis_backbone_int8/s_tready
    add wave /tb_axis_backbone_int8/p3_tvalid /tb_axis_backbone_int8/p3_tready /tb_axis_backbone_int8/p3_tlast
    add wave /tb_axis_backbone_int8/l5_tvalid /tb_axis_backbone_int8/l5_tready /tb_axis_backbone_int8/l5_tlast
}

run -all

if {![batch_mode]} {
    catch {wave zoom full}
} else {
    quit -f
}
