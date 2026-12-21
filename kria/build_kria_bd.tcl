# ==============================================================================
# build_kria_bd.tcl — Helper otomatis membuat Project + Block Design Vivado
# Target  : AMD Kria K26C SOM (xck26-sfvc784-2LV-c)
# Top RTL : yolo26_head_kria_top (AXI4-Lite, LANES=16, K=100, D_ACT=37700)
#
# STATUS  : BELUM DIUJI di Vivado 2026.1 / board fisik (ditulis sesuai standar
#           Vivado IP Integrator API; sesuaikan jika ada perbedaan minor versi).
#
# Cara pakai (dari root repositori):
#   vivado -mode batch -source kria/build_kria_bd.tcl
#   # Atau buka GUI setelah selesai membuat BD:
#   vivado -source kria/build_kria_bd.tcl
# ==============================================================================

# ---- Konfigurasi yang bisa diubah ----
set proj_name   "yolo26_kria_k26c"
set proj_dir    "./vivado_proj"
set part        "xck26-sfvc784-2LV-c"
set bd_name     "yolo26_kria_bd"
set pl_clk_mhz  100            ;# Mulai aman 100 MHz; bisa naikkan ke 150 / 200 jika WNS >= 0
set base_addr   0xA0000000     ;# Cocok dengan kria/kria_host.py
set addr_range  0x01000000     ;# 16 MB (s_axi_awaddr [23:0]); 8 MB pertama aktif (0x000000..0x7FFFFF)
set run_build   1              ;# 1 = jalankan synth + impl + write_bitstream, 0 = berhenti di wrapper

# ---- Validasi direktori kerja ----
set script_dir [file dirname [file normalize [info script]]]
set repo_root  [file normalize [file join $script_dir ".."]]
puts "INFO: repo_root = $repo_root"

# ---- 1. Create Project ----
create_project $proj_name [file join $repo_root $proj_dir] -part $part -force
set_property target_language Verilog [current_project]

# ---- 2. Add EXACTLY 7 RTL Design Sources (JANGAN tambahkan v1_reference/) ----
set rtl_files [list \
    [file join $repo_root "rtl/ram_tdp.v"] \
    [file join $repo_root "rtl/topk_sorter.v"] \
    [file join $repo_root "rtl/conv_engine.v"] \
    [file join $repo_root "rtl/det_post.v"] \
    [file join $repo_root "rtl/yolo26_head_core.v"] \
    [file join $repo_root "rtl/yolo26_head_axil.v"] \
    [file join $repo_root "rtl/yolo26_head_kria_top.v"] \
]
add_files -fileset sources_1 -norecurse $rtl_files
set_property top yolo26_head_kria_top [current_fileset]
update_compile_order -fileset sources_1

# Opsional: Tambahkan testbench simulasi AXI4-Lite
add_files -fileset sim_1 -norecurse [file join $repo_root "tb/tb_axil.v"]
update_compile_order -fileset sim_1

# ---- 3. Create Block Design ----
create_bd_design $bd_name

# 3.1 Add Zynq UltraScale+ MPSoC (PS)
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:* zynq_ultra_ps_e_0]
if {[get_property BOARD_PART [current_project]] ne ""} {
    apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e \
        -config {apply_board_preset "1"} $ps
} else {
    puts "INFO: Raw part dipilih (tanpa Board Preset); konfigurasi PS minimal diterapkan."
}

# Konfigurasi PS: M_AXI_HPM0_FPD 32-bit, HPM1 off, pl_clk0 = pl_clk_mhz, IRQ0 on
set_property -dict [list \
    CONFIG.PSU__USE__M_AXI_GP0 {1} \
    CONFIG.PSU__MAXIGP0__DATA_WIDTH {32} \
    CONFIG.PSU__USE__M_AXI_GP1 {0} \
    CONFIG.PSU__USE__M_AXI_GP2 {0} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ $pl_clk_mhz \
    CONFIG.PSU__FPGA_PL0_ENABLE {1} \
    CONFIG.PSU__USE__IRQ0 {1} \
] $ps

# 3.2 Add Module Reference: yolo26_head_kria_top
create_bd_cell -type module -reference yolo26_head_kria_top yolo26_head_kria_top_0

# 3.3 Run Connection Automation (AXI Interconnect + Reset + Clock)
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list \
    Clk_master "/zynq_ultra_ps_e_0/pl_clk0 (${pl_clk_mhz} MHz)" \
    Clk_slave  "/zynq_ultra_ps_e_0/pl_clk0 (${pl_clk_mhz} MHz)" \
    Clk_xbar   "/zynq_ultra_ps_e_0/pl_clk0 (${pl_clk_mhz} MHz)" \
    Master     "/zynq_ultra_ps_e_0/M_AXI_HPM0_FPD" \
    Slave      "/yolo26_head_kria_top_0/s_axi" \
    ddr_seg    "Auto" \
    intc_ip    "New AXI Interconnect" \
    master_apm "0" \
] [get_bd_intf_pins yolo26_head_kria_top_0/s_axi]

# Hubungkan interrupt irq -> pl_ps_irq0 (opsional; polling tetap jalan)
connect_bd_net [get_bd_pins yolo26_head_kria_top_0/irq] [get_bd_pins zynq_ultra_ps_e_0/pl_ps_irq0]

# 3.4 Set Address Map sesuai kria/kria_host.py (0xA000_0000)
assign_bd_address -offset $base_addr -range $addr_range \
    -target_address_space [get_bd_addr_spaces zynq_ultra_ps_e_0/Data] \
    [get_bd_addr_segs yolo26_head_kria_top_0/s_axi/reg0] -force

# 3.5 Validate & Save BD
validate_bd_design
save_bd_design

# ---- 4. Create HDL Wrapper & Set as Top ----
set bd_file [get_files ${bd_name}.bd]
make_wrapper -files $bd_file -top
set wrapper_file [file join $repo_root $proj_dir "${proj_name}.gen/sources_1/bd/${bd_name}/hdl/${bd_name}_wrapper.v"]
add_files -norecurse $wrapper_file
set_property top ${bd_name}_wrapper [current_fileset]
update_compile_order -fileset sources_1

# ---- 5. Synthesis, Implementation, Bitstream & Reports ----
if {$run_build} {
    set rpt_dir [file join $repo_root "kria/reports"]
    set out_dir [file join $repo_root "kria/bitstream"]
    file mkdir $rpt_dir
    file mkdir $out_dir

    launch_runs synth_1 -jobs 4
    wait_on_run synth_1
    if {[get_property PROGRESS [get_runs synth_1]] != "100%"} {
        error "Synthesis gagal! Cek log di $proj_dir/${proj_name}.runs/synth_1/runme.log"
    }

    launch_runs impl_1 -to_step write_bitstream -jobs 4
    wait_on_run impl_1
    if {[get_property PROGRESS [get_runs impl_1]] != "100%"} {
        error "Implementation/Bitstream gagal! Cek log di $proj_dir/${proj_name}.runs/impl_1/runme.log"
    }

    open_run impl_1
    report_utilization    -file [file join $rpt_dir "impl_utilization.rpt"]
    report_timing_summary -file [file join $rpt_dir "impl_timing.rpt"] -delay_type min_max -max_paths 20
    report_power          -file [file join $rpt_dir "impl_power.rpt"]
    report_ram_utilization -file [file join $rpt_dir "impl_ram.rpt"]

    # Export .bit dan .hwh dengan nama identik untuk PYNQ Overlay
    set bit_src [file join $repo_root $proj_dir "${proj_name}.runs/impl_1/${bd_name}_wrapper.bit"]
    set hwh_src [file join $repo_root $proj_dir "${proj_name}.gen/sources_1/bd/${bd_name}/hw_handoff/${bd_name}.hwh"]
    file copy -force $bit_src [file join $out_dir "yolo26_kria.bit"]
    file copy -force $hwh_src [file join $out_dir "yolo26_kria.hwh"]

    # Optional: Export XSA untuk Vitis / PetaLinux
    write_hw_platform -fixed -include_bit -force -file [file join $out_dir "yolo26_kria.xsa"]

    puts "=================================================================="
    puts "SELESAI!"
    puts "  Bitstream : $out_dir/yolo26_kria.bit"
    puts "  Handoff   : $out_dir/yolo26_kria.hwh"
    puts "  XSA       : $out_dir/yolo26_kria.xsa"
    puts "  Reports   : $rpt_dir/"
    puts "=================================================================="
} else {
    puts "Block Design dan Wrapper selesai dibuat (run_build=0)."
}
