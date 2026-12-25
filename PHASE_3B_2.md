# Phase 3B.2 — Pretrained INT8 Backbone at 160×160

**PASS.** Both consecutive frames matched the integer golden at every L0–L5 boundary, including all 691,200 channel values. L4 and L5 AXI packing and output TLAST also matched. No unresolved numerical or interface blockers for this test.

## Input and parameters

The [generator](phase_3b/backbone_int8/generate.py) verified the Phase 3B.1 checkpoint hash, RGB pixels and normalized FP32 input. It used `phase_2a/yolo26n.pt` and the saved `phase_3b/reference/input_rgb.png` without a second letterbox. Input CHW was 3×160×160, scale 1/127 and zero point 0.

Jose’s `scripts/int8/ekstrak_uji_int8.py` exported 221,360 pretrained weights across 12 convolutions. The [vectors](phase_3b/backbone_int8/vectors/) include 72 parameter files, frozen calibration ranges, six signed INT8 CHW tensors and HWC testbench data. Calibration used asymmetric outputs, PRE_LO = −4 and P99.99 on the **same image** used for verification. These errors characterize this fixture only.

## Quantization against Phase 3B.1 FP32

Each output was dequantized as `(q − zero_point) × scale`. Relative error is the L2 norm of the difference divided by the reference L2 norm. Errors include propagation from earlier layers.

| Layer | CHW | Scale | Zero point | Relative L2 | MAE | Max abs | Output counts at −128 / +127 |
|---|---|---:|---:|---:|---:|---:|---:|
| L0 | 16×80×80 | 0.165328309 | −126 | 1.96% | 0.05502 | 9.0140 | 3,977 / 11 |
| L1 | 32×40×40 | 0.276894886 | −127 | 3.97% | 0.14605 | 15.9419 | 5,340 / 6 |
| L2 | 64×40×40 | 0.046576443 | −122 | 8.55% | 0.09274 | 3.5852 | 9,762 / 10 |
| L3 | 64×20×20 | 0.025072760 | −117 | 5.61% | 0.04207 | 0.5482 | 2,637 / 0 |
| L4 | 128×20×20 | 0.012596354 | −106 | 10.27% | 0.02199 | 0.6033 | 8,284 / 5 |
| L5 | 128×10×10 | 0.017612087 | −112 | 6.29% | 0.03405 | 0.4781 | 1,144 / 2 |

Endpoint counts include valid rounded values. Actual clamp events per image follow, summed across all convolutions within each layer. A value may clip at more than one stage.

| Layer | Conv samples | Pre-SiLU clips low / high | LUT clips low / high | Residual clips low / high |
|---|---:|---:|---:|---:|
| L0 | 102,400 | 20,254 / 11 | 0 / 11 | — |
| L1 | 51,200 | 6,071 / 5 | 0 / 0 | — |
| L2 | 192,000 | 22,920 / 19 | 0 / 12 | 0 / 1 |
| L3 | 25,600 | 92 / 3 | 0 / 0 | — |
| L4 | 96,000 | 363 / 11 | 0 / 6 | 0 / 1 |
| L5 | 12,800 | 28 / 1 | 0 / 2 | — |

The −4 preactivation floor explains frequent negative clipping. P99.99 limits positive peaks. L1’s largest FP32 value was 86.2732 versus a representable maximum of 70.3313. At L5’s largest error, replacing the upstream INT8 result with requantized FP32 L4 reduced absolute error from 0.4781 to 0.0151.

Float replay of the exported model matched the reference within 0.000024 at every layer. The conservative maximum absolute partial sum including bias was 4,485,524, within INT32. Shifts ranged from 21 to 27 and the signed 49-bit requantization bound passed. [Full metrics](phase_3b/backbone_int8/metrics.json) include per-convolution scales, saturation, accumulator ranges and peak errors.

## RTL verification

Questa Altera Starter 2025.2 ran Jose’s AXI testbench with passive taps on the embedded Backbone, seed 42, 20% input bubbles and 30% independent output backpressure. Two identical frames ran without an intervening reset. **392,683 cycles total, 128.63 seconds wall time** for vsim including elaboration and capture, excluding compilation. The 15-minute limit was not reached.

| AXI stream | 32-bit words per frame | Mismatched words, both frames | TLAST per frame, zero-based | TLAST errors |
|---|---:|---:|---|---:|
| RGB input | 25,600 | 0 | Held low by testbench | Untested |
| L4 | 12,800 | 0 | 12,799 | 0 |
| L5 | 3,200 | 0 | 3,199 | 0 |

The [independent checker](phase_3b/backbone_int8/check.py) unpacked each accepted transfer low byte first. All six raw outputs had zero byte mismatches and zero maximum LSB error in each frame. Output stability assertions passed under stalls. Input length was checked by counting accepted pixels. Input TLAST handling remains outside this wrapper’s test. See the [comparison](phase_3b/backbone_int8/rtl_results/comparison.json) and [simulation log](phase_3b/backbone_int8/rtl_results/simulation.log).

To reproduce from the repository root with licensed Questa on PATH, run the following. Regeneration replaces this phase’s outputs. The last command alone rechecks the saved captures.

```sh
.venv/bin/python -B phase_3b/backbone_int8/generate.py
bash phase_3b/backbone_int8/simulate.sh
.venv/bin/python -B phase_3b/backbone_int8/check.py
```

No existing RTL or Head files changed. No L6 or later execution, synthesis or board measurements were performed.
