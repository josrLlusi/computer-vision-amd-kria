# Phase 3B.4B — YOLO26n L10 C2PSA at 160×160

**Software checks passed.** The replay consumed the verified [INT8 L9](phase_3b/integer_l6_l9/golden/L9.npy). All 65 saved integer arrays matched a second arithmetic calculation. Both expanded FP32 paths reproduced the official PyTorch attention, PSA block and C2PSA outputs exactly. The original-input path also matched Phase 3B.1 L10. Repeated export, replay and comparisons were byte-identical.

## Numerical results

Relative L2 compares dequantized integer tensors to the corresponding FP32 operation. The original L9 column includes upstream error. The second uses the same L9 values as integer replay, isolating L10 quantization. Calibration used the latter fixture with P99.99. This is one image.

| Boundary | Shape without batch | Original FP32 L9 | Dequantized INT8 L9 |
|---|---|---:|---:|
| QKV projection | 256×5×5 | 10.661% | 2.548% |
| Scaled spatial scores | 2×25×25 | 4.170% | 1.167% |
| Softmax probabilities | 2×25×25 | 8.361% | 2.609% |
| Weighted values before requantization | 2×64×25 | 9.277% | 2.447% |
| Depthwise positional encoding | 128×5×5 | 11.762% | 3.409% |
| Attention output projection | 128×5×5 | 12.516% | 5.343% |
| First residual | 128×5×5 | 9.693% | 3.491% |
| FFN output before residual | 128×5×5 | 18.325% | 6.720% |
| Second residual | 128×5×5 | 11.260% | 4.297% |
| **L10 output** | **256×5×5** | **11.122%** | **3.518%** |

[Final INT8 tensor](phase_3b/integer_l10/golden/L10.npy) has scale 0.012933614752727036 and zero point −106. Its MAE was 0.021606 versus the original path and 0.008488 versus the same-input path.

## Arithmetic and limits

- Both heads attended to all 25 spatial positions. Each used 32 query/key and 64 value channels. Signed Q8.8 scores had zero clips. All 50 unsigned Q1.15 probability rows summed to exactly 32,768. Two exponential entries rounded to zero. At identical quantized scores, integer softmax alone had 0.01634% relative L2 error and 0.00003858 maximum absolute probability error.
- No overflow. Peak absolute convolution, QK and weighted-value accumulators were 135,416, 31,670 and 4,050,981. Signed rounding, extreme logits, equal logits, shift invariance, head/channel order and depthwise padding checks passed.
- There were 275 preactivation and 5 activation-table clips over 35,200 convolution samples. Weighted-value conversion clipped 1 sample, positional addition 2, the first residual 2 and the second residual 1, each out of 3,200. Concat alignment clipped none. Counts at different stages can overlap.

[Contract and reproduction](phase_3b/integer_l10/CONTRACT.md) · [Parameters and graph](phase_3b/integer_l10/plan.json) · [All tensors](phase_3b/integer_l10/golden/) · [Comparisons](phase_3b/integer_l10/comparison.json) · [Range checks](phase_3b/integer_l10/integer_stats.json)

No blockers. Stopped at L10 with no RTL changes, simulation or synthesis.
