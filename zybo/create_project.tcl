# ==========================================================================
# create_project.tcl - Membuat project Vivado untuk Zybo Z7-10 (XC7Z010)
#
# Syarat:
#   - Device Zynq-7000 terpasang di Vivado (Add Design Tools or Devices)
#   - Board files Digilent terdaftar (lihat zybo/README.md)
#
# Jalankan dari root repo:
#   vivado -mode batch -source zybo/create_project.tcl
# Hasil: folder zybo/vivado_proj/ (di-ignore git)
# ==========================================================================
set proj_name  yolo26_zybo
set proj_dir   zybo/vivado_proj
set part       xc7z010clg400-1
set board_pat  *zybo-z7-10*

create_project $proj_name $proj_dir -part $part -force

# Pakai preset board kalau board files terbaca, kalau tidak lanjut dengan part saja
set bp [lindex [get_board_parts -quiet -latest_file_version $board_pat] 0]
if {$bp ne ""} {
    set_property board_part $bp [current_project]
    puts "INFO: board_part = $bp"
} else {
    puts "WARNING: board files Zybo Z7-10 tidak ditemukan, project hanya memakai part $part"
}

# RTL backbone (Q16.16) + pendukung
add_files -norecurse [list \
    rtl/conv_kxk.sv rtl/stream_fifo.sv rtl/c3k2.sv rtl/backbone_l0_l5.sv ]

# Constraint pin (semua baris masih dikomentari; aktifkan yang dipakai)
add_files -fileset constrs_1 -norecurse zybo/constraints/Zybo-Z7-Master.xdc

set_property top backbone_l0_l5 [current_fileset]
update_compile_order -fileset sources_1
puts "INFO: project dibuat di $proj_dir"
