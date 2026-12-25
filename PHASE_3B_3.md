# Phase 3B.3 — Mixed YOLO26n inference at 160×160

**PASS.** The existing 16-lane Head matched the new integer golden on all 9,425 ACT words, 2,100 BOX words and 100 detection rows before filtering. Both cars remained above the Phase 2A threshold. Their boxes moved by up to 4.70 pixels per coordinate versus Phase 2A INT8.

![Phase 2A FP32, Phase 2A INT8 and mixed RTL detections](phase_3b/mixed_inference/detections.png)

## Actual RTL inputs and graph verification

The [generator](phase_3b/mixed_inference/generate.py) unpacked Phase 3B.2 AXI captures low byte first, checked output TLAST, verified both frames were identical and compared them to the raw RTL taps. It used frame 0, dequantized as `(q − zero_point) × scale` in float64 and converted to FP32 for CPU inference.

| Capture | CHW | Scale | Zero point |
|---|---|---:|---:|
| [L4](phase_3b/backbone_int8/rtl_results/axis_L4.txt) | 128×20×20 | 0.012596353879549308 | −106 |
| [L5](phase_3b/backbone_int8/rtl_results/axis_L5.txt) | 128×10×10 | 0.01761208695413944 | −112 |

Official `phase_2a/yolo26n.pt` modules ran in PyTorch eval mode. A separate control using FP32 L4/L5 reproduced **all 17** saved L6–L22 tensors exactly. Ordered inputs below show the skip routes. Relative L2 is ‖mixed − Phase 3B.1 FP32‖₂ / ‖Phase 3B.1 FP32‖₂.

| Layer | Inputs | CHW | Relative L2 |
|---|---|---|---:|
| L6 | L5 | 128×10×10 | 11.879% |
| L7 | L6 | 256×5×5 | 9.087% |
| L8 | L7 | 256×5×5 | 7.155% |
| L9 | L8 | 256×5×5 | 7.472% |
| L10 | L9 | 256×5×5 | 10.272% |
| L11 | L10 | 256×10×10 | 10.272% |
| L12 | L11, L6 | 384×10×10 | 10.933% |
| L13 | L12 | 128×10×10 | 8.664% |
| L14 | L13 | 128×20×20 | 8.664% |
| L15 | L14, L4 | 256×20×20 | 9.334% |
| L16 | L15 | 64×20×20 | 5.516% |
| L17 | L16 | 64×10×10 | 6.332% |
| L18 | L17, L13 | 192×10×10 | 7.667% |
| L19 | L18 | 128×10×10 | 7.356% |
| L20 | L19 | 128×5×5 | 7.222% |
| L21 | L20, L10 | 384×5×5 | 8.497% |
| L22 | L21 | 256×5×5 | 5.419% |

## Frozen Head and RTL results

Phase 2A scales and zero point 0 were retained. Inputs used nearest-even rounding of `x / scale`, then saturation to [−128, 127]. Quantization error below is relative to the mixed FP32 input at that boundary.

| Input | Scale | Rounded range | Clipped / total | Quantization L2 |
|---|---:|---:|---:|---:|
| P3 / L16 | 0.038376631699209136 | −7…127 | 0 / 25,600 | 1.488% |
| P4 / L19 | 0.035914131975549414 | −8…127 | 0 / 12,800 | 1.633% |
| P5 / L22 | 0.09275933513491172 | −3…126 | 0 / 6,400 | 2.741% |

The program, weights, parameter words, LUT, sigmoid table and metadata matched Phase 2A byte for byte. Simulation loaded the original Head files with [2,800 new input words](phase_3b/mixed_inference/head/act_init.hex). No recalibration or RTL changes.

[Questa 2025.2](phase_3b/mixed_inference/head/simulation.log) ran the Head in **1,375,049 cycles and 45.90 s** wall time including elaboration and dumps, excluding compilation and checking. The [checker](phase_3b/mixed_inference/head/check.log) found **0 ACT, 0 BOX and 0 row mismatches**. Timing covers Head simulation only.

## Detection differences

Confidence > 0.25, K=100 for the RTL Head, no added NMS. Each mixed detection was matched in descending confidence order to the highest-IoU unused same-class reference with IoU ≥ 0.5. Boxes are clipped original-image XYXY pixels. Every detection was COCO class 2, car.

| Car | Source | Confidence | XYXY | IoU with mixed |
|---|---|---:|---|---:|
| 1 | Phase 2A FP32 | 0.888561 | 18.22, 153.34, 376.64, 374.11 | 0.984041 |
| 1 | Phase 2A INT8 | 0.893446 | 20.35, 151.87, 380.45, 372.62 | 0.971689 |
| 1 | Mixed RTL | 0.893446 | 15.66, 153.43, 377.32, 372.62 | — |
| 2 | Phase 2A FP32 | 0.488199 | 349.89, 148.46, 399.00, 228.37 | 0.960947 |
| 2 | Phase 2A INT8 | 0.500008 | 347.57, 147.17, 398.45, 228.58 | 0.964848 |
| 2 | Mixed RTL | 0.500008 | 348.35, 147.95, 399.00, 228.58 | — |

No missed or added detections against either reference. Confidence increased by 0.004885 and 0.011809 versus FP32 and was unchanged versus INT8. Before thresholding, **100/100 ranked boxes, 13/100 scores and 54/100 class IDs** differed from the original Phase 2A INT8 rows. Those are rank comparisons, so reordering can contribute. The Backbone calibration used this same image. This single-image result cannot establish dataset accuracy or board performance.

## Artifacts and reproduction

[Full metrics](phase_3b/mixed_inference/metrics.json) · [Matches and deltas](phase_3b/mixed_inference/detections.json) · [Tensors](phase_3b/mixed_inference/features/) · [RTL and golden files](phase_3b/mixed_inference/head/)

From the repository root with licensed Questa on PATH, these commands regenerate only the mixed run. The last command rechecks saved dumps and renders the comparison.

```sh
.venv/bin/python -B phase_3b/mixed_inference/generate.py
bash phase_3b/mixed_inference/simulate.sh
.venv/bin/python -B phase_3b/mixed_inference/compare.py
```
