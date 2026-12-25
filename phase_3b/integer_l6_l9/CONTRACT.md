# L6–L9 integer reference contract, version 1

## Files and execution

Run from the repository root with the Phase 3B.1 Python environment. These commands replace only this phase's generated files.

```sh
.venv/bin/python -B phase_3b/integer_l6_l9/export.py
.venv/bin/python -B phase_3b/integer_l6_l9/integer.py
.venv/bin/python -B phase_3b/integer_l6_l9/verify.py
(cd phase_3b/integer_l6_l9 && sha256sum -c --quiet SHA256SUMS)
```

- `export.py` checks source hashes, the RTL fixture and official FP32 graph. It uses Ultralytics 8.4.20, PyTorch 2.8.0 CPU eval mode, two threads, seed 0 and the Phase 2A checkpoint. It folds Conv/BatchNorm for the 21 selected projections only. Jose's `scripts/int8/ekstrak_uji_int8.py` supplies calibration, output ranges and parameter serialization.
- `integer.py` needs only NumPy, Jose's integer convolution, `L5.npy`, `plan.json` and `parameters/`. It parses decimal metadata as strings. Runtime uses integer multiplication, summation, shifts, comparisons, indexing and data movement. No model, FP32 feature files or float convolution are used for replay.
- `verify.py` checks every saved integer array using centered integer matrix multiplication, quotient/remainder rounding, independent branch arithmetic and in-bounds pool windows. It uses float only for model and parameter checks, reference activations and numerical measurements. Run all checks without Python's assertion-disabling options.

## Graph and storage

Batch one, signed INT8 CHW, with no batch axis. `plan.json` lists each tensor's producer, ordered inputs, shape, scale and zero point. Each Conv includes its checkpoint path (remove L from the layer prefix to index the model sequence), OIHW shape, kernel, stride, weight scales, preactivation domain and activation. Consumers follow from the input lists.

The input is frame 0 from Phase 3B.3's `features/L5_rtl.npy`, decoded from Phase 3B.2 AXI transfers. It matches the Phase 3B.2 integer L5 golden exactly. Its CHW shape is 128×10×10, scale 0.01761208695413944 and zero point −112.

- L6 and L8 each project the input with a 1×1 convolution and split into equal contiguous channel halves A and B. Nested C3k takes B. Its main 1×1 projection feeds two consecutive Bottlenecks, each with two 3×3 convolutions and a shortcut from that Bottleneck's input. Concatenate the second sum followed by the separate 1×1 projection of B. Project this concat with 1×1. The outer concat is [A, B, nested result], followed by the final 1×1. The outer half widths are 64 and 128, the nested main widths 32 and 64.
- L7 uses dense 3×3 stride 2 with one padded pixel per side. All other convolutions have stride 1.
- L9 projects 256→128 linearly, then applies three successive 5×5 stride-1 signed maxima, padding two pixels with −128, equivalent to omitting out-of-bounds values. The four levels retain identical quantization. Concatenate [projection, pool1, pool2, pool3], apply 512→256 Conv + SiLU, then add the original L8. No activation follows this sum.

Each `parameters/<name>.*.hex` file contains one hexadecimal scalar per line. Signed values use two's complement. Weights (`w`) are INT8, OIHW with kernel x fastest. Bias (`b`) is INT32, multiplier (`m`) UINT16, shift (`s`) unsigned in one byte, all in output-channel order. `lut` has 256 INT8 entries and `pad` one INT8 input zero point. Residual and branch multipliers and shared shifts are in the corresponding JSON nodes.

Each `golden/<name>.npy` is a signed INT8 output, including L5, both split halves, aligned operands, concatenations, pools and residuals. Extra suffixes identify the internal stages in the same CHW shape.

| Suffix | Type | Semantics |
|---|---|---|
| .acc | INT32 | Convolution sum including folded bias |
| .weighted | INT32 | Centered residual or alignment numerator before shifting |
| .rounded | INT32 | Shifted integer before saturation, including the target zero point |
| .pre | INT8 | Saturated preactivation before the LUT |

## Quantization and arithmetic

Real value = s × (q − z). A tensor has one positive s and signed zero point z. Saturation clamps to [−128, 127]. Export-time round means nearest with ties to even. Runtime R(v,h) = (v + 2^(h−1)) arithmetic-right-shifted h bits, with ties toward positive infinity, including negative ties.

Calibration uses one fixed image, the official FP32 L6–L9 path from the dequantized RTL L5. No random sample selection or recalibration during inference. For signed ranges use the 99.99th percentiles of max(x,0) and max(−x,0), separately, each floored at 1e−12. Set hi to the former and lo to the negative of the latter. For a common concat domain use the largest positive and negative extents across operands. Then s = (hi − lo)/255 and z = −128 − round(lo/s). Split and pooling preserve the input domain.

For each Conv, evaluate the folded weights on its FP32 calibration input in Jose's float64 calibration routine. Standard SiLU preactivation uses the same percentile rule with lo bounded below by −4. L9.cv1 uses Jose's linear symmetric intermediate, s_pre = P99.99(|pre|)/127 and z_pre = 0, without the −4 floor. Its output uses an asymmetric linear LUT. All convolution output domains are calibrated on the activated or linear outputs respectively.

For each output channel let sw = max(max|w|, 1e−12)/127. Then use the following operations with si and zi from the input tensor.

```text
wq    = clamp(round(w / sw), -127, 127)
r     = si * sw / s_pre
bq    = round(b / (si * sw) + z_pre / r) - zi * sum(wq)
h     = floor(log2(65535 / r))
M     = round(r * 2^h)
acc   = bq + sum(q_input * wq)
pre_q = sat8(R(acc * M, h))
yq    = lut[pre_q + 128]
lut[j] = sat8(round(f((j - 128 - z_pre) * s_pre) / s_out) + z_out)
```

Here f is SiLU except for L9.cv1, where it is identity. Convolution is unflipped cross-correlation with floor(kernel/2) padding filled with zi. Stride-2 samples are centered on coordinates 0, 2, 4, … . Input centering and the preactivation offset are already folded into bq. Do not subtract zi a second time.

Joins use explicit scale conversion. A residual's target domain comes from its FP32 sum. For each operand i, let r_i = s_i/s_out. Take h = min(40, floor(log2(65535/max(r_i)))) and M_i = round(r_i × 2^h). The numerator is sum((q_i − z_i) × M_i). Apply R once to this sum, add z_out, then saturate. Concat alignment uses the same formula with one operand per conversion. Identical domains pass through. Concatenation itself copies the aligned INT8 channels in plan order.

## Checks and interpretation

All products and sums use widened INT64 intermediates before checked narrowing. Export and replay require M in 1…65535 and h in 1…40. For every channel the bound B = |bq| + 128 × sum(|wq|) must stay below 2^31. B × M + 2^(h−1) must stay below 2^48 for the signed 49-bit rounded product. For joins, sum(max(128+z_i,127−z_i) × M_i) plus rounding must fit signed INT32. Shapes are checked against the expanded official graph. Directed checks cover all 40 shift counts, signed ties, saturation, single rounding across residual terms and negative-border max pooling.

`integer_stats.json` records observed accumulator ranges, static bounds, clipping and output endpoints. `comparison.json` records clamp rates and per-node relative L2, MAE, maximum absolute error, RMSE and cosine similarity. Relative L2 = ‖dequantized − reference‖₂ / ‖reference‖₂. Each expanded FP32 graph is checked against the official module outputs and saved L6–L9 tensors. Inserted alignment nodes use the unquantized operand as their comparison target. LUT clipping counts out-of-range entries actually addressed, with repeats. Endpoint occupancy alone does not imply clipping. Stage counts can overlap.
