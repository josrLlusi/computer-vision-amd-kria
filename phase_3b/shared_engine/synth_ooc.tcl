# Vivado non-project OOC synthesis only. Run from any working directory.
set here [file dirname [file normalize [info script]]]
set rtl [file normalize [file join $here ../../rtl/shared]]
set out [file join $here vivado_ooc]
set part xck26-sfvc784-2LV-c
file mkdir $out
set_part $part
read_verilog -sv [list [file join $rtl int8_mac8.sv] [file join $rtl shared_conv.sv]]
read_xdc [file join $here clock.xdc]
synth_design -top shared_conv -part $part -mode out_of_context -flatten_hierarchy rebuilt
set clk_obj [get_clocks -quiet engine_clk]
if {[llength $clk_obj] != 1 || [get_property PERIOD $clk_obj] != 10.000} {
    error "engine_clk 100 MHz constraint missing"
}
report_clocks -file [file join $out clocks.rpt]
report_utilization -file [file join $out utilization.rpt]
report_utilization -hierarchical -file [file join $out hierarchy.rpt]
report_timing_summary -delay_type min_max -max_paths 20 -report_unconstrained -file [file join $out timing_synth.rpt]
write_checkpoint -force [file join $out shared_conv_synth.dcp]
puts "Synthesis reports written to $out"
