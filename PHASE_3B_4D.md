# Phase 3B.4D — Full integer YOLO26n at 160×160

**Head RTL passed with zero mismatches.** On the original image, integer software reproduced every saved L0–L22 and P3–P5 tensor, both L4/L5 AXI frames and the 2,800 packed input words. The existing 16-lane Head matched all 9,425 activation words, 2,100 box words and 100 ranked rows in **1,375,049 cycles and 46.30 s**. Only the Head ran in RTL this phase. [Simulation](phase_3b/full_integer/head/simulation.log) · [Checker](phase_3b/full_integer/head/check.log) · [Layer checks](phase_3b/full_integer/original.json)

## Original image

Both cars matched all baselines. Integer confidence and original-image XYXY pixels were **0.89345** at (18.79, 153.43, 380.45, 374.18) and **0.50001** at (348.35, 147.95, 399.00, 228.58).

| Saved reference | Matches | Mean IoU | Mean confidence change |
|---|---:|---:|---:|
| Phase 2A FP32 | 2/2 | 0.9741 | +0.0083 |
| Phase 2A INT8 Head | 2/2 | 0.9733 | 0 |
| Phase 3B.3 mixed | 2/2 | 0.9880 | 0 |

[Four-way visualization](phase_3b/full_integer/original.png) · [RTL rows](phase_3b/full_integer/head/rows.txt)

## Additional images

**20/20 completed in 11.10 s** using the frozen parameters and 20 distinct [COCO val2017 images](phase_3b/full_integer/sample.json) selected by category before inference. The local archive was partial. All selected JPEGs passed CRC checks. The three software controls reproduced every original reference row before evaluation. No per-image calibration or tuning occurred.

The comparison uses confidence > 0.25, no additional NMS and descending integer confidence. Each detection takes the highest unused same-class IoU ≥ 0.50 in original-image coordinates. IoU and confidence changes use matched pairs only. Changes are integer minus reference. These are agreement measurements on a selected sample. No ground-truth mAP was computed.

| Software control | Reference | Integer | Matched | Missing | Extra | Mean IoU | Mean Δ confidence | Mean absolute Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 23 | 29 | 21 | 2 | 8 | 0.9585 | −0.0766 | 0.0990 |
| FP32 + INT8 Head | 30 | 29 | 24 | 6 | 5 | 0.9671 | +0.0101 | 0.0710 |
| Mixed | 36 | 29 | 27 | 9 | 2 | 0.9697 | −0.0451 | 0.0451 |

All detections paired on 13/20 images against FP32, including three empty pairs. **All eight extra detections scored 0.25670**, the first frozen sigmoid code above the cutoff. The largest matched confidence difference was 0.2863. In [368900](phase_3b/full_integer/evaluation/000000368900.json), one integer TV matched the closer of two overlapping FP32 TV boxes. In [428280](phase_3b/full_integer/evaluation/000000428280.txt), the bench scored 0.10655 versus 0.25540 in FP32.

## Numerical checks

No accumulator overflow occurred. Across all 21 images, peak absolute convolution accumulators were 362,274 for L0–L22 and 90,959 for the Head. Conservative partial-sum bounds were 5,229,344 and 1,613,952. P3–P5 conversion clipped **0/940,800** values. Attention scores and Head box outputs had zero clips.

| Clipping site | Original | Additional 20 |
|---|---:|---:|
| L0–L22 preactivation | 53,480 / 862,400 | 985,570 / 17,248,000 |
| L0–L22 activation LUT | 56 | 1,903 |
| Addition / scale alignment | 22 / 344 | 1,078 / 7,688 |
| Attention weighted values | 2 | 492 |
| Head preactivation / LUT / class logits | 10 / 8 / 1 | 423 / 486 / 0 |

[Runner and reproduction](phase_3b/full_integer/README.md) · [20 visualizations and records](phase_3b/full_integer/evaluation/README.md) · [Complete range and agreement totals](phase_3b/full_integer/evaluation/summary.json) · [Evaluation log](phase_3b/full_integer/evaluation.log)

No blockers. Existing RTL, parameters and earlier artifacts were preserved. No synthesis ran. Stopped after Phase 3B.4D.
