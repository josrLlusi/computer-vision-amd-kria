# Phase 3B.4C — Integer YOLO26n Neck at 160×160

**Software checks passed.** The L11–L22 replay used the verified L4, L6 and L10 INT8 tensors. All 296 saved integer arrays matched the second calculation. Both expanded FP32 graphs matched official PyTorch forwards exactly at all 12 layers. A second export, integer replay and comparison produced byte-identical artifacts.

## Frozen Head inputs

The [packed input](phase_3b/integer_neck/act_init.hex) contains 2,800 128-bit words. All 44,800 bytes round-tripped with zero mismatches and zero boundary clips. Zero points are 0. Bases count 128-bit words. The original Phase 2A vectors passed the same unpacking check.

| Output | CHW | Exact scale | Base | vs original | vs same input | Conversion alone |
|---|---|---:|---:|---:|---:|---:|
| [P3](phase_3b/integer_neck/golden/P3.npy) | 64×20×20 | 0.038376631699209136 | 0 | 7.518% | 3.986% | 1.492% |
| [P4](phase_3b/integer_neck/golden/P4.npy) | 128×10×10 | 0.035914131975549414 | 1600 | 9.281% | 4.722% | 1.512% |
| [P5](phase_3b/integer_neck/golden/P5.npy) | 256×5×5 | 0.09275933513491172 | 2400 | 8.924% | 6.556% | 3.412% |

All errors are relative L2. Original uses Phase 3B.1 FP32. Same input starts the entire FP32 Neck from the dequantized L4/L6/L10 fixture. Conversion alone compares each packed output to its native dequantized Neck tensor. These percentages are not additive. Calibration used this one fixture at P99.99.

## Native Neck outputs

Local controls run each official layer on its actual dequantized parent tensors, before any alignment for that layer.

| Layer | Ordered parents | CHW | vs original | vs same input | vs local |
|---|---|---|---:|---:|---:|
| L11 | L10 | 256×10×10 | 11.122% | 0% | 0% |
| L12 | L11, L6 | 384×10×10 | 11.708% | 1.069% | 1.069% |
| L13 | L12 | 128×10×10 | 9.714% | 2.981% | 2.861% |
| L14 | L13 | 128×20×20 | 9.714% | 2.981% | 0% |
| L15 | L14, L4 | 256×20×20 | 9.993% | 2.535% | 0.944% |
| L16 | L15 | 64×20×20 | 7.356% | 3.704% | 3.422% |
| L17 | L16 | 64×10×10 | 8.056% | 3.989% | 1.749% |
| L18 | L17, L13 | 192×10×10 | 9.028% | 3.612% | 0.922% |
| L19 | L18 | 128×10×10 | 9.138% | 4.452% | 3.957% |
| L20 | L19 | 128×5×5 | 8.981% | 3.883% | 1.857% |
| L21 | L20, L10 | 384×5×5 | 9.890% | 3.184% | 0.905% |
| L22 | L21 | 256×5×5 | 8.356% | 5.660% | 4.878% |

## Numerical checks

- 38 convolutions, 891,008 pretrained weights and 232 HEX files. Peak absolute accumulator 346,548. Conservative partial-sum bound 5,015,424. No overflow. Signed rounding and saturation tests passed.
- 2,364 preactivation and 12 activation LUT clips over 254,400 samples. Concat alignment clipped 2 of 268,800 values, both on L6 entering L12. Additions clipped 8 of 38,400 values.
- L22 had zero score clips. All 50 softmax rows summed to 32,768. Weighted-value conversion clipped one of 3,200 samples.

[Contract and reproduction](phase_3b/integer_neck/CONTRACT.md) · [Plan](phase_3b/integer_neck/plan.json) · [Comparisons](phase_3b/integer_neck/comparison.json) · [Range checks](phase_3b/integer_neck/integer_stats.json) · [All tensors](phase_3b/integer_neck/golden/)

Stopped after input packing. No Head execution, RTL changes, simulation or synthesis. No blockers.
