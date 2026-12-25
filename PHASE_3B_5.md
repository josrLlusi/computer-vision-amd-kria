# Phase 3B.5 — Shared INT8 convolution engine

**21/21 RTL cases passed with zero mismatches.** One [configurable engine](rtl/shared/shared_conv.sv) and [eight-lane MAC](rtl/shared/int8_mac8.sv) executed 11 pretrained convolutions and 10 directed or seeded tests. All 174,339 INT32 accumulator values, saturated preactivation codes and output bytes matched at their respective boundaries. The pretrained subset covered 169,600 output bytes. L17 consumed L16's RTL output directly, without a reset or software reload.

The engine supports signed asymmetric INT8, folded per-channel bias, signed rounding, saturation, exported linear and SiLU tables, 1×1 and 3×3 kernels, strides 1 and 2, dense and depthwise operation. All **78** exported L0–L22 convolution geometries [fit the descriptor limits](phase_3b/shared_engine/geometry.json). Numerical simulation sampled 11 of those 78.

## Measured RTL results

Questa completed in **69.13 seconds**. Across the 21 successful commands, the bench measured 5,048,828 cycles, 152,072 reads and 22,201 writes of 64 bits each. These counts include 192,412 request and response stall cycles. They describe this test suite and its memory model.

| Pretrained convolution | Cycles | Reads | Writes |
|---|---:|---:|---:|
| L0 | 2,035,085 | 31,872 | 12,800 |
| L6.m.0.m.0.cv1 | 165,489 | 4,144 | 400 |
| L9.cv2 | 545,219 | 34,912 | 800 |
| L10 QKV / depthwise PE / projection | 206,942 / 67,031 / 104,242 | 9,136 / 1,136 / 4,784 | 800 / 400 / 400 |
| L16 | 612,894 | 8,992 | 3,200 |
| L17 | 599,432 | 17,568 | 800 |
| L22 QKV / depthwise PE / projection | 206,766 / 67,004 / 104,361 | 9,136 / 1,136 / 4,784 | 800 / 400 / 400 |

The [bench](tb/shared/tb_shared.sv) passed reset during a pending read, MAC drain and stalled write, delayed responses, completion backpressure, invalid descriptors, invalid shifts, read/write faults and deliberate INT32 overflow. Directed vectors covered signed half ties, saturation, odd edges, channel tails and maximum filter size.

## Resource feasibility

Four output rows per stripe and eight cached filters bound local arrays to **102,720 bytes**. The two large arrays would use about **25 RAMB36 blocks** under ideal 512×72 packing. A single outstanding request and repeated filter reads trade throughput for a small, testable controller.

[Local Quartus analysis and synthesis](phase_3b/shared_engine/local_map.summary) passed for Cyclone V with inferred RAMs. Its [seven warnings](phase_3b/shared_engine/local_map_details.txt) concern Vivado RAM attributes, parameter RAM forwarding and aligned address pins. **K26 utilization and 100 MHz timing remain unverified.** Vivado was unavailable locally. The [OOC script](phase_3b/shared_engine/synth_ooc.tcl) targets xck26-sfvc784-2LV-c with a [10 ns clock](phase_3b/shared_engine/clock.xdc). No shared workstation was accessed.

[Contract and reproduction](phase_3b/shared_engine/README.md) · [Simulation log](phase_3b/shared_engine/simulation.log) · [Per-case counts](phase_3b/shared_engine/runs.csv) · [Summary](phase_3b/shared_engine/summary.json)

Existing RTL and numerical exports are unchanged. No network scheduler, attention engine or DDR AXI master was added. Stopped after Phase 3B.5.
