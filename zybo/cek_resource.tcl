# ==========================================================================
# cek_resource.tcl - Sintesis out-of-context satu modul untuk melihat
# pemakaian LUT/DSP/BRAM di sebuah part, tanpa membuat project.
#
# Jalankan dari root repo (file .hex hasil scripts/ekstrak_uji_backbone.py
# harus sudah ada di root, karena bobot dibaca saat elaborasi):
#   vivado -mode batch -source zybo/cek_resource.tcl -tclargs <part> <target>
#
#   <part>   : xc7z010clg400-1 (Zybo Z7-10, default) atau xck26-sfvc784-2LV-c (K26)
#   <target> : l0      (Conv layer 0 Q16.16, default)
#              l0_int8 (Conv layer 0 INT8, butuh i8_*.hex dari scripts/int8/ekstrak_uji_int8.py)
#              backbone (L0..L5 Q16.16, IMG 640)
#
# Laporan: zybo/reports/util_<target>_<part>.rpt
# ==========================================================================
set part   [expr {[llength $argv] > 0 ? [lindex $argv 0] : "xc7z010clg400-1"}]
set target [expr {[llength $argv] > 1 ? [lindex $argv 1] : "l0"}]

read_verilog -sv [list rtl/conv_kxk.sv rtl/stream_fifo.sv rtl/c3k2.sv rtl/backbone_l0_l5.sv \
                       rtl/int8/conv_kxk_int8.sv]

switch $target {
    l0 {
        synth_design -top conv_kxk -part $part -mode out_of_context \
            -generic IMAGE_WIDTH=640 -generic IMAGE_HEIGHT=640 \
            -generic IN_CHANNELS=3 -generic OUT_CHANNELS=16 \
            -generic KERNEL=3 -generic STRIDE=2 -generic PAR_IC=3 -generic PAR_OC=2 \
            -generic WEIGHT_FILE=L0.w.hex -generic BIAS_FILE=L0.b.hex
    }
    l0_int8 {
        synth_design -top conv_kxk_int8 -part $part -mode out_of_context \
            -generic IMAGE_WIDTH=640 -generic IMAGE_HEIGHT=640 \
            -generic IN_CHANNELS=3 -generic OUT_CHANNELS=16 \
            -generic KERNEL=3 -generic STRIDE=2 -generic PAR_IC=3 -generic PAR_OC=2
    }
    backbone {
        synth_design -top backbone_l0_l5 -part $part -mode out_of_context -generic IMG=640
    }
    default { error "target tidak dikenal: $target (pilih l0 atau backbone)" }
}

file mkdir zybo/reports
set rpt zybo/reports/util_${target}_${part}.rpt
report_utilization -file $rpt
puts "INFO: laporan di $rpt"
