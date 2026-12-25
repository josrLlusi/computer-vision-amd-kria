# Phase 3B.4A — YOLO26n integer L6–L9, 160×160

**PASS for the software reference.** All 136 saved integer arrays matched the arithmetic checks. Both expanded FP32 control runs reproduced all four official layer outputs exactly. Repeated export and integer replay produced byte-identical parameters, plan and golden arrays.

The input was the captured Phase 3B.2 RTL L5 from Phase 3B.3, verified against the integer golden. Calibration used this same fixture, P99.99 and SiLU preactivation floor −4. The replay used integer arithmetic only. The 21 convolutions contain 888,832 pretrained weights. L6 and L8 each include a nested C3k with two residual Bottlenecks. L7 uses stride 2. L9 uses a linear first projection, three successive signed max pools, concat, SiLU projection and the L8 shortcut.

## Output accuracy

Phase 3B.1 measures cumulative error from the original FP32 pipeline. Phase 3B.3 starts with the same dequantized RTL L5, isolating the additional L6–L9 quantization error. Errors are relative L2 unless labeled MAE.

| Layer | CHW | Scale | Zero point | vs 3B.1 | vs 3B.3 | MAE vs 3B.1 / 3B.3 |
|---|---|---:|---:|---:|---:|---:|
| L6 | 128×10×10 | 0.014099410 | −108 | 12.434% | 3.724% | 0.03009 / 0.00969 |
| L7 | 256×5×5 | 0.016824994 | −111 | 9.933% | 4.294% | 0.03525 / 0.01194 |
| L8 | 256×5×5 | 0.018496224 | −113 | 7.852% | 3.649% | 0.03128 / 0.01411 |
| L9 | 256×5×5 | 0.021230908 | −102 | 8.635% | 4.417% | 0.04095 / 0.02085 |

## Arithmetic and clipping

No overflow. The largest conservative partial-sum bound was 5,229,344. All rounded products fit signed 49 bits. Convolution shifts were 22–27. Signed tie, saturation, residual and negative-border pooling tests passed.

| Layer | Peak absolute accumulator | Pre-LUT clips / samples | LUT clips | Concat alignment clips / samples | Residual clips / samples |
|---|---:|---:|---:|---:|---:|
| L6 | 146,226 | 248 / 51,200 | 4 | 0 / 22,400 | 2 / 6,400 |
| L7 | 224,019 | 64 / 6,400 | 1 | — | — |
| L8 | 204,229 | 428 / 25,600 | 2 | 342 / 11,200 | 4 / 3,200 |
| L9 | 151,362 | 323 / 9,600 | 1 | — | 1 / 6,400 |

All 342 L8 alignment clips occurred on the third outer concat input, where −129 became −128. The largest layer-output error against Phase 3B.3 occurred at L7, where the FP32 peak 5.07555 exceeded the calibrated maximum 4.00435. No tuning was applied. Results are specific to this image.

[Contracts and reproduction](phase_3b/integer_l6_l9/CONTRACT.md) · [Full-precision plan](phase_3b/integer_l6_l9/plan.json) · [Parameters](phase_3b/integer_l6_l9/parameters/) · [Golden tensors](phase_3b/integer_l6_l9/golden/) · [Arithmetic checks](phase_3b/integer_l6_l9/integer_stats.json) · [Comparisons](phase_3b/integer_l6_l9/comparison.json)

Stopped at L9. No RTL changes, simulation or synthesis. No blockers.
