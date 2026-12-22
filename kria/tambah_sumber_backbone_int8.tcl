# ==========================================================================
# tambah_sumber_backbone_int8.tcl - Masukkan backbone YOLO26n L0-L5 INT8
# (AXI-Stream) ke proyek Vivado KV260 yang sedang terbuka, sebagai module
# reference: klik kanan di diagram -> Add Module -> axis_bb_i8_top.
#
# Jalankan di Tcl Console Vivado:
#   set IMG 640; source D:/computer-vision-amd-kria/kria/tambah_sumber_backbone_int8.tcl
# Syarat: python kria/siapkan_data_backbone_int8.py --size <IMG> sudah dijalankan.
#
# Block design yang dibutuhkan:
#   axi_dma_0 (MM2S + S2MM) : M_AXIS_MM2S -> s_axis,  m_axis_p3 -> S_AXIS_S2MM
#   axi_dma_1 (S2MM saja)   : m_axis_l5 -> S_AXIS_S2MM
# ==========================================================================
if {![info exists IMG]} { set IMG 640 }

set here [file dirname [file normalize [info script]]]
set repo [file dirname $here]
set data "$here/data_bb_i8"
set gen  "$here/gen"

foreach f {L0i8.w.hex L2i8.cv1.w.hex L4i8.cv2.lut.hex L5i8.w.hex L5i8.pad.hex} {
    if {![file exists "$data/$f"]} {
        error "$data/$f belum ada. Jalankan dulu: python kria/siapkan_data_backbone_int8.py --size $IMG"
    }
}

file mkdir $gen
set fh [open "$gen/axis_bb_i8_top.v" w]
puts $fh "// Dibangkitkan oleh kria/tambah_sumber_backbone_int8.tcl - JANGAN diedit (IMG=$IMG)
// Backbone YOLO26n L0-L5 INT8: ${IMG}x${IMG}x3 -> P3 [expr {$IMG/8}]x[expr {$IMG/8}]x128 dan L5 [expr {$IMG/16}]x[expr {$IMG/16}]x128
module axis_bb_i8_top (
    (* X_INTERFACE_INFO = \"xilinx.com:signal:clock:1.0 aclk CLK\" *)
    (* X_INTERFACE_PARAMETER = \"ASSOCIATED_BUSIF s_axis:m_axis_p3:m_axis_l5, ASSOCIATED_RESET aresetn\" *)
    input  wire        aclk,
    (* X_INTERFACE_INFO = \"xilinx.com:signal:reset:1.0 aresetn RST\" *)
    (* X_INTERFACE_PARAMETER = \"POLARITY ACTIVE_LOW\" *)
    input  wire        aresetn,

    input  wire \[31:0\] s_axis_tdata,
    input  wire        s_axis_tvalid,
    output wire        s_axis_tready,
    input  wire        s_axis_tlast,

    output wire \[31:0\] m_axis_p3_tdata,
    output wire        m_axis_p3_tvalid,
    input  wire        m_axis_p3_tready,
    output wire        m_axis_p3_tlast,

    output wire \[31:0\] m_axis_l5_tdata,
    output wire        m_axis_l5_tvalid,
    input  wire        m_axis_l5_tready,
    output wire        m_axis_l5_tlast
);
    axis_backbone_int8 #(.IMG($IMG), .FILE_DIR(\"$data/\")) u (
        .aclk(aclk), .aresetn(aresetn),
        .s_axis_tdata(s_axis_tdata), .s_axis_tvalid(s_axis_tvalid),
        .s_axis_tready(s_axis_tready), .s_axis_tlast(s_axis_tlast),
        .m_axis_p3_tdata(m_axis_p3_tdata), .m_axis_p3_tvalid(m_axis_p3_tvalid),
        .m_axis_p3_tready(m_axis_p3_tready), .m_axis_p3_tlast(m_axis_p3_tlast),
        .m_axis_l5_tdata(m_axis_l5_tdata), .m_axis_l5_tvalid(m_axis_l5_tvalid),
        .m_axis_l5_tready(m_axis_l5_tready), .m_axis_l5_tlast(m_axis_l5_tlast));
endmodule"
close $fh

set files [list \
    "$repo/rtl/stream_fifo.sv" \
    "$repo/rtl/int8/conv_kxk_int8.sv" \
    "$repo/rtl/int8/c3k2_int8.sv" \
    "$repo/rtl/int8/backbone_l0_l5_int8.sv" \
    "$repo/rtl/axis/axis_unpack.v" \
    "$repo/rtl/axis/axis_backbone_int8.v" \
    "$gen/axis_bb_i8_top.v"]
foreach f $files {
    if {[llength [get_files -quiet $f]] == 0} { add_files -norecurse $f }
}
foreach f [lsearch -all -inline $files *.sv] { set_property file_type SystemVerilog [get_files $f] }
update_compile_order -fileset sources_1

puts "=================================================================="
puts " axis_bb_i8_top siap (IMG=$IMG). Add Module -> axis_bb_i8_top"
puts "   axi_dma_0: M_AXIS_MM2S -> s_axis, m_axis_p3 -> S_AXIS_S2MM"
puts "   axi_dma_1 (tanpa MM2S): m_axis_l5 -> S_AXIS_S2MM"
puts "=================================================================="
