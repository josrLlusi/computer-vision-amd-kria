# ==========================================================================
# tambah_sumber.tcl - Masukkan blok uji layer 0 (Q16.16, AXI-Stream) ke
# proyek Vivado KV260 yang sudah ada, supaya bisa dipakai di block design
# sebagai module reference (klik kanan di diagram -> Add Module -> axis_l0_top).
#
# Jalankan di Tcl Console Vivado (proyek sudah terbuka):
#   source D:/computer-vision-amd-kria/kria/tambah_sumber.tcl
# Ukuran citra (harus sama dengan --size di siapkan_data_l0.py), default 640:
#   set IMG 320; source .../kria/tambah_sumber.tcl
#
# Syarat: python kria/siapkan_data_l0.py sudah dijalankan (kria/data/*.hex ada).
# ==========================================================================
if {![info exists IMG]} { set IMG 640 }

set here [file dirname [file normalize [info script]]]
set repo [file dirname $here]
set data "$here/data"
set gen  "$here/gen"

foreach f {L0.w.hex L0.b.hex sigmoid_lut.hex} {
    if {![file exists "$data/$f"]} {
        error "$data/$f belum ada. Jalankan dulu: python kria/siapkan_data_l0.py --size $IMG"
    }
}

# Pembungkus dengan path bobot absolut dan info antarmuka untuk block design
file mkdir $gen
set fh [open "$gen/axis_l0_top.v" w]
puts $fh "// Dibangkitkan oleh kria/tambah_sumber.tcl - JANGAN diedit (IMG=$IMG)
// Layer 0 YOLO26n: Conv 3x3/2, 3 -> 16 saluran, Q16.16, ${IMG}x${IMG} -> [expr {$IMG/2}]x[expr {$IMG/2}]
// s_axis: 3 word 32-bit per piksel (R, G, B); m_axis: 16 word per piksel, TLAST di akhir frame
module axis_l0_top (
    (* X_INTERFACE_INFO = \"xilinx.com:signal:clock:1.0 aclk CLK\" *)
    (* X_INTERFACE_PARAMETER = \"ASSOCIATED_BUSIF s_axis:m_axis, ASSOCIATED_RESET aresetn\" *)
    input  wire        aclk,
    (* X_INTERFACE_INFO = \"xilinx.com:signal:reset:1.0 aresetn RST\" *)
    (* X_INTERFACE_PARAMETER = \"POLARITY ACTIVE_LOW\" *)
    input  wire        aresetn,

    input  wire \[31:0\] s_axis_tdata,
    input  wire        s_axis_tvalid,
    output wire        s_axis_tready,
    input  wire        s_axis_tlast,

    output wire \[31:0\] m_axis_tdata,
    output wire        m_axis_tvalid,
    input  wire        m_axis_tready,
    output wire        m_axis_tlast
);
    axis_conv_kxk #(
        .IMAGE_WIDTH($IMG), .IMAGE_HEIGHT($IMG), .IN_CHANNELS(3), .OUT_CHANNELS(16),
        .KERNEL(3), .STRIDE(2), .PAR_IC(3), .PAR_OC(2),
        .WEIGHT_FILE(\"$data/L0.w.hex\"),
        .BIAS_FILE(\"$data/L0.b.hex\"),
        .SIGMOID_FILE(\"$data/sigmoid_lut.hex\")
    ) u (
        .aclk(aclk), .aresetn(aresetn),
        .s_axis_tdata(s_axis_tdata), .s_axis_tvalid(s_axis_tvalid),
        .s_axis_tready(s_axis_tready), .s_axis_tlast(s_axis_tlast),
        .m_axis_tdata(m_axis_tdata), .m_axis_tvalid(m_axis_tvalid),
        .m_axis_tready(m_axis_tready), .m_axis_tlast(m_axis_tlast));
endmodule"
close $fh

set files [list \
    "$repo/rtl/conv_kxk.sv" \
    "$repo/rtl/axis/axis_pack.v" \
    "$repo/rtl/axis/axis_unpack.v" \
    "$repo/rtl/axis/axis_conv_kxk.v" \
    "$gen/axis_l0_top.v"]
foreach f $files {
    if {[llength [get_files -quiet $f]] == 0} { add_files -norecurse $f }
}
set_property file_type SystemVerilog [get_files "$repo/rtl/conv_kxk.sv"]
update_compile_order -fileset sources_1

puts "=================================================================="
puts " axis_l0_top siap (IMG=$IMG). Di block design: klik kanan -> Add Module -> axis_l0_top"
puts "   AXI DMA M_AXIS_MM2S -> axis_l0_top/s_axis"
puts "   axis_l0_top/m_axis  -> AXI DMA S_AXIS_S2MM"
puts "   aclk = clock yang sama dengan DMA, aresetn = peripheral_aresetn"
puts "=================================================================="
