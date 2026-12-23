# ==========================================================================
# bangun_gabungan_t2.tcl - Bitstream KV260: tahap 1 (backbone L0-L5 INT8 + head tim) + mesin tahap 2
# (layer 6-22 INT8), sampai .bit dan .hwh. Mode batch:
#   cd /d <S>
#   E:\amd\2026.1\Vivado\bin\vivado.bat -mode batch -nojournal -log build.log -source <repo>/kria/tahap2/bangun_gabungan_t2.tcl
#
# Block design:
#   backbone : axi_dma_0 MM2S -> s_axis ; m_axis_p3 -> axi_dma_0 S2MM ; m_axis_l5 -> axi_dma_1 S2MM  (data HP0)
#   head     : AXI-Lite @ 0xA000_0000 (16 MB), irq -> pl_ps_irq0
#   tahap 2  : t2_mesin_top AXI-Lite @ 0xA102_0000 (64 KB), AXI4 master 128 bit -> S_AXI_HP1_FPD
#   DMA      : AXI-Lite @ 0xA100_0000 dan 0xA101_0000
# Variabel (set sebelum source bila perlu): S (folder kerja), HEAD_RTL (salinan RTL head tim dengan RAM besar
# di UltraRAM, sama dengan build tahap 1), IMG (320).
# ==========================================================================
if {![info exists S]}        { set S D:/kv_gab2 }
if {![info exists HEAD_RTL]} { set HEAD_RTL D:/kv_gab/head_rtl }
if {![info exists IMG]}      { set IMG 320 }
if {![info exists STRATEGI]} { set STRATEGI Congestion_SpreadLogic_high }
set REPO [file dirname [file dirname [file dirname [file normalize [info script]]]]]
set DATA $REPO/kria/data_bb_i8
file mkdir $S/gen
file mkdir $S/out

create_project -force gab_t2 $S/proj -part xck26-sfvc784-2LV-c
set_property board_part [lindex [lsort [get_board_parts -quiet *kv260_som*]] end] [current_project]

# ---- pembungkus backbone (IMG)
set fh [open "$S/gen/axis_bb_i8_top.v" w]
puts $fh "// Dibangkitkan oleh kria/tahap2/bangun_gabungan_t2.tcl (IMG=$IMG)
module axis_bb_i8_top (
    (* X_INTERFACE_INFO = \"xilinx.com:signal:clock:1.0 aclk CLK\" *)
    (* X_INTERFACE_PARAMETER = \"ASSOCIATED_BUSIF s_axis:m_axis_p3:m_axis_l5, ASSOCIATED_RESET aresetn\" *)
    input  wire        aclk,
    (* X_INTERFACE_INFO = \"xilinx.com:signal:reset:1.0 aresetn RST\" *)
    (* X_INTERFACE_PARAMETER = \"POLARITY ACTIVE_LOW\" *)
    input  wire        aresetn,
    input  wire \[31:0\] s_axis_tdata,    input  wire s_axis_tvalid,    output wire s_axis_tready,    input  wire s_axis_tlast,
    output wire \[31:0\] m_axis_p3_tdata, output wire m_axis_p3_tvalid, input  wire m_axis_p3_tready, output wire m_axis_p3_tlast,
    output wire \[31:0\] m_axis_l5_tdata, output wire m_axis_l5_tvalid, input  wire m_axis_l5_tready, output wire m_axis_l5_tlast
);
    axis_backbone_int8 #(.IMG($IMG), .FILE_DIR(\"$DATA/\")) u (
        .aclk(aclk), .aresetn(aresetn),
        .s_axis_tdata(s_axis_tdata), .s_axis_tvalid(s_axis_tvalid), .s_axis_tready(s_axis_tready), .s_axis_tlast(s_axis_tlast),
        .m_axis_p3_tdata(m_axis_p3_tdata), .m_axis_p3_tvalid(m_axis_p3_tvalid), .m_axis_p3_tready(m_axis_p3_tready), .m_axis_p3_tlast(m_axis_p3_tlast),
        .m_axis_l5_tdata(m_axis_l5_tdata), .m_axis_l5_tvalid(m_axis_l5_tvalid), .m_axis_l5_tready(m_axis_l5_tready), .m_axis_l5_tlast(m_axis_l5_tlast));
endmodule"
close $fh

set sv  [list $REPO/rtl/stream_fifo.sv $REPO/rtl/int8/conv_kxk_int8.sv $REPO/rtl/int8/c3k2_int8.sv \
              $REPO/rtl/int8/backbone_l0_l5_int8.sv \
              $REPO/rtl/tahap2/t2_conv.sv $REPO/rtl/tahap2/t2_elt.sv $REPO/rtl/tahap2/t2_attn.sv $REPO/rtl/tahap2/t2_mesin.sv]
set v   [list $REPO/rtl/axis/axis_unpack.v $REPO/rtl/axis/axis_backbone_int8.v $S/gen/axis_bb_i8_top.v \
              $REPO/rtl/tahap2/t2_mesin_top.v]
set hd  [list $HEAD_RTL/ram_tdp.v $HEAD_RTL/topk_sorter.v $HEAD_RTL/conv_engine.v $HEAD_RTL/det_post.v \
              $HEAD_RTL/yolo26_head_core.v $HEAD_RTL/yolo26_head_axil.v $HEAD_RTL/yolo26_head_kria_top.v]
add_files -norecurse [concat $sv $v $hd]
foreach f $sv { set_property file_type SystemVerilog [get_files $f] }
update_compile_order -fileset sources_1

# ---- block design
create_bd_design design_1
proc ipv {n} { return [lindex [lsort [get_ipdefs -all xilinx.com:ip:${n}:*]] end] }
create_bd_cell -type ip -vlnv [ipv zynq_ultra_ps_e] zynq_ultra_ps_e_0
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} [get_bd_cells zynq_ultra_ps_e_0]
set_property -dict [list CONFIG.PSU__USE__M_AXI_GP0 {1} CONFIG.PSU__USE__M_AXI_GP1 {0} CONFIG.PSU__USE__M_AXI_GP2 {0} \
    CONFIG.PSU__USE__S_AXI_GP2 {1} CONFIG.PSU__USE__S_AXI_GP3 {1} CONFIG.PSU__SAXIGP3__DATA_WIDTH {128} \
    CONFIG.PSU__FPGA_PL0_ENABLE {1} CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {100} \
    CONFIG.PSU__USE__IRQ0 {1}] [get_bd_cells zynq_ultra_ps_e_0]

create_bd_cell -type module -reference yolo26_head_kria_top yolo_head
create_bd_cell -type module -reference axis_bb_i8_top yolo_bb
create_bd_cell -type module -reference t2_mesin_top yolo_t2

set dmacfg [list CONFIG.c_include_sg {0} CONFIG.c_sg_length_width {26} \
    CONFIG.c_m_axi_mm2s_data_width {32} CONFIG.c_m_axis_mm2s_tdata_width {32} \
    CONFIG.c_m_axi_s2mm_data_width {32} CONFIG.c_s_axis_s2mm_tdata_width {32} \
    CONFIG.c_mm2s_burst_size {16} CONFIG.c_s2mm_burst_size {16}]
create_bd_cell -type ip -vlnv [ipv axi_dma] axi_dma_0
set_property -dict $dmacfg [get_bd_cells axi_dma_0]
create_bd_cell -type ip -vlnv [ipv axi_dma] axi_dma_1
set_property -dict $dmacfg [get_bd_cells axi_dma_1]
set_property CONFIG.c_include_mm2s {0} [get_bd_cells axi_dma_1]

# kontrol (HPM0): head, kedua DMA, mesin tahap 2 di satu interconnect
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config {Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} Master {/zynq_ultra_ps_e_0/M_AXI_HPM0_FPD} Slave {/yolo_head/s_axi} ddr_seg {Auto} intc_ip {New AXI Interconnect} master_apm {0}} [get_bd_intf_pins yolo_head/s_axi]
foreach sl {axi_dma_0/S_AXI_LITE axi_dma_1/S_AXI_LITE yolo_t2/s_axi} {
    apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} Master {/zynq_ultra_ps_e_0/M_AXI_HPM0_FPD} Slave /$sl ddr_seg {Auto} intc_ip {/ps8_0_axi_periph} master_apm {0}] [get_bd_intf_pins $sl]
}
# data DMA (HP0): ketiga kanal lewat satu SmartConnect
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config {Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} Master {/axi_dma_0/M_AXI_MM2S} Slave {/zynq_ultra_ps_e_0/S_AXI_HP0_FPD} ddr_seg {Auto} intc_ip {New AXI SmartConnect} master_apm {0}} [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP0_FPD]
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config {Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} Master {/axi_dma_0/M_AXI_S2MM} Slave {/zynq_ultra_ps_e_0/S_AXI_HP0_FPD} ddr_seg {Auto} intc_ip {/axi_smc} master_apm {0}} [get_bd_intf_pins axi_dma_0/M_AXI_S2MM]
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config {Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} Master {/axi_dma_1/M_AXI_S2MM} Slave {/zynq_ultra_ps_e_0/S_AXI_HP0_FPD} ddr_seg {Auto} intc_ip {/axi_smc} master_apm {0}} [get_bd_intf_pins axi_dma_1/M_AXI_S2MM]
# data mesin tahap 2 (HP1, 128 bit)
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config {Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} Master {/yolo_t2/m_axi} Slave {/zynq_ultra_ps_e_0/S_AXI_HP1_FPD} ddr_seg {Auto} intc_ip {New AXI SmartConnect} master_apm {0}} [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP1_FPD]

connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXIS_MM2S] [get_bd_intf_pins yolo_bb/s_axis]
connect_bd_intf_net [get_bd_intf_pins yolo_bb/m_axis_p3] [get_bd_intf_pins axi_dma_0/S_AXIS_S2MM]
connect_bd_intf_net [get_bd_intf_pins yolo_bb/m_axis_l5] [get_bd_intf_pins axi_dma_1/S_AXIS_S2MM]
set rstn [get_bd_pins [get_bd_cells -filter {VLNV =~ *proc_sys_reset*}]/peripheral_aresetn]
foreach c {yolo_bb yolo_t2} {
    if {[llength [get_bd_nets -quiet -of_objects [get_bd_pins $c/aclk]]] == 0} {
        connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] [get_bd_pins $c/aclk]
    }
    if {[llength [get_bd_nets -quiet -of_objects [get_bd_pins $c/aresetn]]] == 0} {
        connect_bd_net $rstn [get_bd_pins $c/aresetn]
    }
}
connect_bd_net [get_bd_pins yolo_head/irq] [get_bd_pins zynq_ultra_ps_e_0/pl_ps_irq0]
# irq mesin tahap 2 tidak disambung: PS membaca status lewat AXI-Lite (polling)

# alamat: head tetap di 0xA000_0000 (sesuai notebook tim)
set dsp [get_bd_addr_spaces zynq_ultra_ps_e_0/Data]
assign_bd_address -offset 0xA0000000 -range 16M -target_address_space $dsp [get_bd_addr_segs yolo_head/s_axi/*] -force
assign_bd_address -offset 0xA1000000 -range 64K -target_address_space $dsp [get_bd_addr_segs axi_dma_0/S_AXI_LITE/*] -force
assign_bd_address -offset 0xA1010000 -range 64K -target_address_space $dsp [get_bd_addr_segs axi_dma_1/S_AXI_LITE/*] -force
assign_bd_address -offset 0xA1020000 -range 64K -target_address_space $dsp [get_bd_addr_segs yolo_t2/s_axi/*] -force
assign_bd_address

validate_bd_design
save_bd_design
foreach sp [get_bd_addr_spaces] {
    foreach a [get_bd_addr_segs -quiet -of_objects $sp] { puts "ALAMAT: $sp [get_property NAME $a] [get_property OFFSET $a] [get_property RANGE $a]" }
}
make_wrapper -files [get_files design_1.bd] -top -import
set_property top design_1_wrapper [current_fileset]
update_compile_order -fileset sources_1
if {[catch {set_property strategy $STRATEGI [get_runs impl_1]} e]} { puts "STRATEGI tidak ada ($e), pakai bawaan" }

for {set i 1} {$i <= 3} {incr i} {
    catch { launch_runs impl_1 -to_step write_bitstream -jobs 2 }
    catch { wait_on_run impl_1 }
    set st [get_property STATUS [get_runs impl_1]]
    puts "PERCOBAAN $i: $st"
    if {[string match "*write_bitstream Complete*" $st]} break
    foreach r [get_runs] { if {[string match "*ERROR*" [get_property STATUS $r]] || [string match "*failed*" [get_property STATUS $r]]} { puts "ULANG: $r"; reset_run $r } }
}
puts "IMPL STATUS: [get_property STATUS [get_runs impl_1]]"
puts "WNS: [get_property STATS.WNS [get_runs impl_1]]  WHS: [get_property STATS.WHS [get_runs impl_1]]"
open_run impl_1
report_utilization -file $S/util.rpt
report_utilization -hierarchical -hierarchical_depth 4 -file $S/util_hier.rpt
report_timing_summary -file $S/timing.rpt
report_power -file $S/power.rpt
foreach b [glob -nocomplain [get_property DIRECTORY [get_runs impl_1]]/*.bit] { file copy -force $b $S/out/yolo_t2.bit }
foreach h [glob -nocomplain $S/proj/*.gen/sources_1/bd/design_1/hw_handoff/design_1.hwh] { file copy -force $h $S/out/yolo_t2.hwh }
puts "OUT: [glob -nocomplain $S/out/*]"
