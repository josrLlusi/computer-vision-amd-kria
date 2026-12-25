# L10 numerical contract and replay

## Reproduction

Run from the repository root with the Phase 3B environment and Python assertions enabled. Each step writes only this phase's generated files. To reproduce inference alone use the second command.

```sh
.venv/bin/python -B phase_3b/integer_l10/calibrate.py
.venv/bin/python -B phase_3b/integer_l10/replay.py
.venv/bin/python -B phase_3b/integer_l10/validate.py
(cd phase_3b/integer_l10 && sha256sum --check --quiet SHA256SUMS)
```

The exporter checks Phase 3B.4A and Phase 3B.1 checksums, the pretrained checkpoint and Jose's exporter. It copies the verified INT8 L9 codes without requantizing. The input has CHW 256×5×5, scale 0.021230908483403855 and zero point −102. Calibration uses the FP32 graph from that dequantized input with PyTorch eval mode, CPU, seed 0 and two threads. The original FP32 L9 is reserved for comparison.

`replay.py` uses NumPy integer kernels, [Phase 3B.4A arithmetic](../integer_l6_l9/integer.py), `L9.npy`, `plan.json` and 43 HEX files. Decimal metadata is read as strings. No weights are fused, calibrated or computed from float at inference. `attention.py` takes packed QKV, input and weighted-output zero points, a configuration and an exponential LUT. Its head counts and channel widths are parameters and its spatial dimensions come from the input. It returns the weighted map and the original V map separately for positional encoding. It has no layer-number dependency.

## Graph, parameters and storage

The ordered nodes in [plan.json](plan.json) give parent names, shape, scale, zero point, module path and integer coefficients. All arrays in [golden/](golden/) omit the batch dimension. Dtypes and observed ranges are in [integer_stats.json](integer_stats.json). Values follow x = s × (q − z). For per-channel weight scales the channel index is the output filter.

1. Apply 1×1 Conv + SiLU to L9. Split CHW channels 0–127 as the bypass and 128–255 as the PSA branch. Keep their shared affine domain.
2. Linear QKV projects 128→256. Flatten positions as n = 5y + x. View channels as [head, 128, position]. **Within each head**, take channels 0–31 for Q, 32–63 for K and 64–127 for V. All three use the QKV scale 0.04492799270750143 and zero point 4.
3. Compute spatial attention as below. Form the positional encoding from the original V, reshaped to CHW in head-major order. Each of its 128 linear 3×3 filters sees only its corresponding channel. Edge padding is the V zero point. Add this encoding to the requantized weighted values, then apply a linear 1×1 projection.
4. Add the original PSA branch to the projection. Apply a 128→256 SiLU 1×1 FFN convolution followed by a linear 256→128 convolution. Add the first residual to that FFN output. Align the bypass and second residual to a common domain, concatenate in that order, then apply 256→256 Conv + SiLU.

Seven folded Conv/BN projections contain 246,912 signed INT8 weights. Each projection has six scalar-per-line HEX files. The suffixes are `w` (OIHW signed byte, kernel x fastest), `b` (corrected signed 32-bit bias), `m` (unsigned 16-bit multiplier), `s` (shift stored in one byte), `lut` (256 signed bytes) and `pad` (input zero point). Signed fields are two's complement. PE weights are 128×1×3×3. Calibration uses a diagonal expansion only to compute one shared activation range. Export and replay use the compact depthwise filters.

## Convolution and joins

The [Phase 3B.4A contract](../integer_l6_l9/CONTRACT.md) applies, including symmetric per-filter weights, P99.99 signed activation ranges, the −4 lower preactivation floor for SiLU and a symmetric pre-code for linear projections remapped through an affine linear LUT. All convolutions have stride 1. Calibration and LUT generation round ties to even. Runtime R(x,h) = (x + 2^(h−1)) arithmetic-shifted right h places, with ties toward positive infinity. Saturation follows rounding.

- Convolution sums raw input codes times signed weights plus the folded bias. Padding uses the input zero point. Apply R(acc × M,h), clamp to [−128,127] and use code + 128 to index the LUT. The extra arrays `.acc`, `.rounded` and `.pre` capture the bias-inclusive accumulator, shifted value and saturated pre-code.
- For positional addition, both residuals and concat alignment, sum M_i × (q_i − z_i) in one common denominator, round once with R, add the destination zero point, then saturate to INT8. The extra arrays `.weighted` and `.rounded` hold the numerator and unclipped output. Branch alignment uses one term. Each M_i approximates 2^h × s_i/s_out. The bypass and final PSA branch use the union of their calibrated ranges.

## Integer spatial attention

The following computation is per head. Q, K and V are widened before subtracting their zero point. Products and sums use INT64 in software to check narrower hardware bounds. Query i indexes rows, key j indexes columns.

| Stage | Stored format | Operation |
|---|---|---|
| qk | INT32 | D[i,j] = sum over d of Q[d,i] × K[d,j] |
| scores_raw, scores | INT32 then INT16 Q8.8 | Clamp R(D × 47893,19) to signed 16 bits. The coefficient approximates 256 × s_qkv² / sqrt(32). |
| row_max, distance, index | INT16, UINT16, UINT16 | Subtract each score from its row maximum with widening. Clamp the nonnegative distance to 3072 for indexing. |
| exp | UINT16 Q1.15 | `exp.hex` contains round(32768 × exp(−i/256)) for i = 0…3072, 6,146 bytes. Beyond 12 score units the rounded exponential is zero. |
| denom | UINT32 | Sum the 25 exponential codes. At least one is 32768. |
| prob, remainder | UINT16 Q1.15, UINT32 | Sequential quotient and remainder over keys, as below. |
| av_heads | INT32 | Sum centered V[d,j] × prob[i,j] over j, shape 2×64×25. Scale s_qkv / 32768. |
| av_raw, av | INT32 then INT8 | R(av_heads × 38230,30) + 17, then saturate and reshape to CHW. The factor includes the probability denominator. |

Eight score fractional bits permit direct LUT addressing at 1/256 steps and a range of −128 through 127.99609375. Unsigned probability codes 0…32768 represent both zero and one exactly. Row-wise normalization uses only integer division with a running remainder. For denominator S start with carry = floor(S/2). For each key in raster order:

```text
numerator = (exp_code << 15) + carry
prob_code, carry = divmod(numerator, S)
```

This is equivalent to differencing adjacent rounded cumulative probabilities, with half ties up. The carry returns to its starting value after the final key, so row sums are exactly 32768. Equal logits may differ by one probability code. The remainder is saved after each division. A serial divider can serve one row at a time.

For this configuration S ≤ 819,200 and numerator ≤ 1,074,561,023. The centered QK magnitude is bounded by 32 × 132² = 557,568. The normalized weighted sum is bounded by 132 × 32768 = 4,325,376. Both fit INT32. The largest convolution partial-sum bound is 1,714,665. The replay checks all multiplier products plus rounding offsets against signed 49-bit limits and join sums against signed 32-bit limits.

## Validation

[validate.py](validate.py) verifies a second calculation using centered integer convolution, position-major QKV slicing, quotient/remainder rounding and full-prefix division for softmax. It checks directed rounding, saturation, uniform logits, extreme logits and invariance to a row offset. The expanded reference is checked against the checkpoint's actual Attention, PSABlock and C2PSA forwards on both inputs. [comparison.json](comparison.json) reports each boundary's L2 error relative to its own reference norm, MAE, maximum absolute error, RMSE and cosine similarity. It also isolates the softmax approximation by applying floating-point softmax to exactly the saved Q8.8 scores. This last check excludes projection and score errors.
