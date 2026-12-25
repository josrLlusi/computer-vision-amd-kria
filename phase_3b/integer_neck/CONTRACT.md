# Neck integer reference and handoff

## Reproduction

Run from the root with the Phase 3B Python environment and assertions enabled. The scripts write only in this directory. The second command alone replays the exported integer data.

```sh
.venv/bin/python -B phase_3b/integer_neck/build.py
.venv/bin/python -B phase_3b/integer_neck/infer.py
.venv/bin/python -B phase_3b/integer_neck/check.py
(cd phase_3b/integer_neck && sha256sum --check --quiet SHA256SUMS)
```

The inputs are signed CHW arrays with real value (code − zero point) × scale. The exporter verifies prior checksums before copying these files.

| Source | CHW | Scale | Zero point |
|---|---|---:|---:|
| Phase 3B.2 vectors/L4.npy | 128×20×20 | 0.012596353879549308 | −106 |
| Phase 3B.4A golden/L6.npy | 128×10×10 | 0.014099409706696115 | −108 |
| Phase 3B.4B golden/L10.npy | 256×5×5 | 0.012933614752727036 | −106 |

[plan.json](plan.json) records all 112 named nodes, shapes, ordered inputs, checkpoint paths, quantization domains and parameter hashes. The reference field identifies the corresponding FP32 tensor, including the operand before an inserted scale conversion. [integer_stats.json](integer_stats.json) records all saved array types, ranges and arithmetic bounds. [comparison.json](comparison.json) records errors, cosine similarity and clipping by operation.

## Computation

- [build.py](build.py) calibrates once on the FP32 Neck with all three integer inputs dequantized. It uses the Phase 2A checkpoint in CPU eval mode, seed 0, two threads, P99.99 ranges and a −4 lower preactivation floor for SiLU. The FP32 reference using original inputs is separate from calibration.
- [infer.py](infer.py) uses signed integer tensors, integer products, comparisons, indexing and shifts. Decimal metadata is read as strings. L11 and L14 replicate each pixel twice per spatial axis. Concats copy channels in checkpoint order after aligning operands to a shared domain. Alignment uses the maximum positive and negative percentile extents across operands. Split outputs retain the parent's scale and zero point.
- The [Phase 3B.4A graph](../integer_l6_l9/export.py) supplies the nested C3k2 template for L13, L16 and L19. Each nested main branch runs two shortcut Bottlenecks before concat with its bypass. The outer concat places the two split halves first. L17 and L20 use folded learned 3×3 convolutions with stride 2 and one pixel of zero-point padding.
- L22 splits a 256-channel projection into halves. The second goes through a 128→64→128 shortcut Bottleneck and one PSABlock. The outer projection consumes [first half, second half, PSA result]. The [Phase 3B.4B attention kernel](../integer_l10/attention.py) and exponential table are reused with L22-specific projections and multipliers. Two heads each attend over 25 positions with 32 query/key and 64 value channels. Score conversion uses multiplier 58,395 and shift 20. Weighted-value conversion uses 53,825 and shift 30. The positional convolution is depthwise on the unweighted V map. The projection residual precedes the FFN residual.
- The [convolution and join contract](../integer_l6_l9/CONTRACT.md) and [attention contract](../integer_l10/CONTRACT.md) apply. In particular, runtime shifts add half a unit before arithmetic right shift, with ties toward positive infinity. Residual terms share a denominator and round once. INT64 intermediates check signed 32-bit sum and 49-bit product limits. Export uses nearest-even rounding. Each convolution has signed OIHW weights, corrected INT32 biases, per-channel multipliers and shifts, a padding code and an activation LUT. The corresponding HEX suffixes are w, b, m, s, pad and lut. The exponential and three boundary tables complete the export.

## Packed outputs

The native L16 and L19 activations feed the subsequent stride-2 convolutions. Separate copies of L16/L19/L22 are converted to the frozen Phase 2A P3/P4/P5 scales. Each 256-entry INT8 table maps source code q at index q+128 to clamp(round_even((q−z)×s/s_head), −128, 127). This matches the original input quantizer for every source code without floating-point replay. No calibration changes are made to the Head.

[act_init.hex](act_init.hex) holds only the 2,800 input words. In raster order each pixel has C/16 consecutive channel chunks. Channel 0 is the least significant byte of the first word. The address is base + (y×width+x)×(C/16) + floor(channel/16). Bases 0, 1600 and 2400 correspond to 32-bit host word indices 0, 6400 and 9600. Each line prints 32 hex digits, most significant first.

[check.py](check.py) compares the expanded FP32 controls with official forwards and all original L11–L22 tensors with Phase 3B.1. It checks integer outputs, convolution accumulators, shifted codes, preactivations, weighted sums and spatial attention taps independently. Matrix products use centered inputs, rounding uses quotient/remainder and attention uses position-major indexing with full-prefix normalization. Boundary LUTs are checked exhaustively. A separate decoder validates both new and original packed vectors against their respective CHW tensors. No detection computation is performed.
