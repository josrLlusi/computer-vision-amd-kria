# Phase 3B — Architecture and integration audit

**Recommendation: adopt Approach B, extend Jose’s asymmetric INT8 architecture, preserve the verified Detection Head, and use DDR-backed, time-multiplexed computation for the remaining network.**

The project has two valuable independently developed components that provide a credible path toward complete pretrained inference on Kria.

- Jose’s INT8 Backbone L0–L5, including streaming RTL, quantization tooling, integer references and routed KV260 implementation reports.
- Our pretrained INT8 Detection Head L23, including bit-exact RTL verification, pretrained parameters, post-processing and Kria integration infrastructure.

The principal remaining work is implementing an accurate L6–L22 computational graph and establishing a numerical contract between these components.

**The existing Q8.8 Neck should be retained as a functional integration reference. It requires substantial architectural correction before it can be considered a pretrained YOLO26n implementation.**

---

## 1. Executive assessment

| Component | Current status | Phase 3B decision |
|---|---|---|
| Official pretrained checkpoint | Available, SHA-256 verified | Preserve as authoritative model |
| Existing Q16.16 Backbone L0–L5 | Implemented | Retain as reference |
| Jose INT8 Backbone L0–L5 | Integer verification and routed implementation evidence | Adopt |
| Existing Backbone L6/L8 | Incorrect C3k2 variant | Replace |
| Existing L7 | Correct fundamental convolution type | Port to INT8 |
| Existing L9 SPPF | Structural discrepancies | Correct and port |
| Existing L10 C2PSA | Attention mathematics incorrect | Reimplement |
| Existing Q8.8 Neck | Functional transport tests passed | Retain for reference |
| Existing L17/L20 downsampling | Missing learned convolution | Replace |
| Existing L22 | Incorrect block count and attention implementation | Reimplement |
| Existing Neck–Head bridge | Transport verified under previous contract | Adapt or bypass initially |
| Pretrained INT8 Head | Bit-exact RTL verification | Freeze |
| Jose AXI-Stream interfaces | Useful existing integration infrastructure | Reuse |
| Complete pretrained FPGA inference | Unverified | Phase 3B onward |

### Most important findings

1. **Jose’s INT8 architecture is a significantly better starting point for pretrained inference.**
2. **The two INT8 implementations have different activation quantization contracts.** Directly connecting their tensors would produce incorrect results.
3. **The existing Q8.8 Neck has architectural discrepancies beyond quantization.**
4. **YOLO26n requires two instances of genuine spatial attention functionality**, at L10 and inside L22.
5. **Kria has sufficient computational resources to justify continued development, but the existing fully instantiated streaming architecture cannot simply be extended layer by layer.**
6. **The first integration target should be 160×160 with independently verified layer boundaries and DDR-backed intermediate tensors.**

---

## 2. Audit scope and evidence

I performed the audit without switching branches, modifying files, merging, cherry-picking, running simulation or running synthesis.

I also inspected the serialized module hierarchy inside the actual pretrained checkpoint using read-only metadata inspection. This allowed me to verify the architecture against the checkpoint itself, including the nested C3k2 variants.

### Reference notation

Throughout this audit:

- **M** refers to local commit `2bbebf5`.
- **J** refers to `origin/jose-integration` at `e5b9824`.
- **U** refers to the installed Ultralytics 8.4.20 source under `.venv/lib/python3.10/site-packages/ultralytics/`.
- **E** refers to Jose’s evidence directory `catatan/bukti/backbone_int8/` at `e5b9824`.

For example, `J:rtl/int8/conv_kxk_int8.sv:310–328` refers to Jose’s version of that file.

### Evidence classifications

| Classification | Meaning |
|---|---|
| Verified during audit | Directly inspected Git objects, source, checkpoint metadata or file contents |
| Recorded measurement | Existing simulation logs, benchmark outputs or Vivado reports |
| Reported | Described in progress notes or supplied as project status |
| Derived | Calculated from tensor dimensions or inspected parameter dimensions |
| Proposed | Recommended future architecture or acceptance criterion |

No new performance or accuracy measurements were generated.

---

# 3. Git history and branch divergence

## 3.1 Actual repository state

| Property | Value |
|---|---|
| Current branch | `marco/phase3b-int8-integration` |
| Current commit | `2bbebf5` |
| Jose branch | `origin/jose-integration` |
| Jose commit | `e5b9824` |
| Merge base | `bd3c3a653ac510ae463de35448d503a9546d9490` |
| Local-only commits | 17 |
| Jose-only commits | 3 |

The branches have developed independently from the common ancestor.

```text
                         17 local commits
                    ┌──────────────────────── 2bbebf5
                    │                         Marco
bd3c3a653ac510ae ───┤
                    │
                    └── 765a4c8 ── 4a9f175 ── e5b9824
                                              Jose
```

Jose’s commits are:

| Commit | Development |
|---|---|
| `765a4c8` | INT8 convolution, C3k2, Backbone L0–L5, asymmetric activations, AXI-Stream and testbenches |
| `4a9f175` | Kria deployment package and Zybo project |
| `e5b9824` | Progress notes, simulation evidence, Vivado reports and architecture comparison |

## 3.2 Missing files versus actual deletions

This distinction is important.

A direct comparison between our current branch and Jose’s branch shows **175 paths appearing as deleted** when viewed in the direction from our branch toward Jose’s branch.

The merge-base comparison establishes what actually happened.

| Changes relative to common ancestor | Our branch | Jose’s branch |
|---|---:|---:|
| Added files | 175 | 75 |
| Modified files | 2 | 2 |
| Deleted files | 1 | **0** |
| Total changed files | 178 | 77 |

**Jose did not delete our Head, Neck, verification infrastructure, pretrained references or Kria implementation files.**

Those files were developed independently after the branches diverged.

The actual deletion on our branch relative to the common ancestor is:

```text
hls/axis_demo.cpp
```

Jose’s only modifications to files already present at the merge base are:

```text
.gitignore
rtl/conv_kxk.sv
```

Our modifications to existing files are:

```text
.gitignore
README.md
```

The only overlapping modified path is `.gitignore`.

These findings come from `git merge-base`, `git rev-list --left-right --count`, `git diff --name-status`, `git diff --no-renames` and `git ls-tree`.

## 3.3 Integration implications

The source trees have relatively little direct filename overlap. The principal risks are architectural and numerical.

Jose also modified the existing Q16.16 `rtl/conv_kxk.sv`, adding a pipelined MAC and SiLU implementation with different internal memory organization.

**Reference:** `J:rtl/conv_kxk.sv:11–39`.

That modification should be reviewed independently from the INT8 adoption. It is unnecessary to replace our existing Q16.16 reference implementation simply to obtain Jose’s new INT8 modules.

### Recommended future import scope

| Directory or file | Recommendation |
|---|---|
| `rtl/int8/` | Adopt |
| `rtl/axis/` | Adopt relevant interfaces |
| `scripts/int8/` | Adopt and extend |
| `tb/int8/` | Adopt |
| `sim/run_sim_int8.do` | Adopt |
| `sim/run_sim_axis_int8.do` | Adopt |
| `kria/siapkan_data_backbone_int8.py` | Adopt with preprocessing corrections |
| `kria/tambah_sumber_backbone_int8.tcl` | Retain as deployment reference |
| `kria/uji_backbone_int8.ipynb` | Retain as board validation reference |
| `catatan/` | Preserve engineering evidence |
| `rtl/conv_kxk.sv` | Review separately |
| `.gitignore` | Reconcile manually |
| `zybo/` | Optional for the Kria objective |

No integration operation was performed.

---

# 4. Jose’s INT8 architecture audit

## 4.1 Implemented architecture

Jose has implemented a complete streaming front section of the pretrained model.

```text
RGB image
    │
    ▼
L0  Conv 3×3 / 2        3 → 16
    │
L1  Conv 3×3 / 2       16 → 32
    │
L2  C3k2               32 → 64
    │
L3  Conv 3×3 / 2       64 → 64
    │
L4  C3k2               64 → 128
    ├────────────────────────────► L4 skip for L15
    │
L5  Conv 3×3 / 2      128 → 128
    │
    ▼
Future L6
```

**References:**

- `J:rtl/int8/backbone_l0_l5_int8.sv:7–20`
- `J:rtl/int8/backbone_l0_l5_int8.sv:47–100`

The L4 fork is explicitly implemented at lines 90–94.

This is an appropriate boundary for incremental integration because both tensors needed by the remaining network are exposed.

## 4.2 INT8 convolution engine

**File:** `J:rtl/int8/conv_kxk_int8.sv`

The convolution engine implements:

- Signed INT8 inputs.
- Signed INT8 weights.
- INT32 accumulation.
- INT32 bias.
- Per-output-channel unsigned 16-bit requantization multiplier.
- Per-output-channel shift.
- A 256-entry activation LUT.
- Configurable INT8 padding corresponding to input zero point.
- Time-multiplexed input and output channel processing.
- Pipelining with output backpressure.

| Function | Source lines |
|---|---|
| Supported convolution modes | 6–15 |
| Weight and parameter files | 24–28, 41–45 |
| Bias, multiplier, LUT and padding storage | 91–105 |
| Padding and streaming | 129–158 |
| Pipeline architecture | 207–216 |
| Signed arithmetic widths | 238–248 |
| Backpressure handling | 253 |
| Signed multiplication | 278–292 |
| Accumulation and bias | 295–310 |
| Requantization | 315–325 |
| Activation LUT | 328 |

The supported convolution types cover most dense convolution operations needed by the remaining network.

The most useful reuse candidates are:

- 1×1 stride-1 convolution.
- 3×3 stride-1 convolution.
- 3×3 stride-2 convolution.

Depthwise convolution and general grouped convolution require additional support or a separate implementation.

## 4.3 Asymmetric activation quantization

Jose’s quantization system uses the affine relationship

\[
x_{\mathrm{real}} = s_x(q_x-z_x)
\]

where:

- \(q_x\) is a signed INT8 activation.
- \(s_x\) is the activation scale.
- \(z_x\) is the signed integer zero point.

The weights use symmetric per-output-channel quantization.

\[
s_{w,c}=\frac{\max |w_c|}{127}
\]

\[
q_{w,c}=\operatorname{clip}
\left(
\operatorname{round}\left(\frac{w_c}{s_{w,c}}\right),
-127,127
\right)
\]

The preactivation zero point and input zero-point correction are folded into the bias.

\[
b_{q,c}=
\operatorname{round}
\left(
\frac{b_c}{s_xs_{w,c}}+
\frac{z_{\mathrm{pre}}}{r_c}
\right)
-z_x\sum_i q_{w,c,i}
\]

where

\[
r_c=\frac{s_xs_{w,c}}{s_{\mathrm{pre}}}
\]

The runtime accumulator can therefore operate directly on signed INT8 values.

\[
A_c=b_{q,c}+\sum_i q_{x,i}q_{w,c,i}
\]

**References:**

- `J:scripts/int8/ekstrak_uji_int8.py:7–24`
- `J:scripts/int8/ekstrak_uji_int8.py:133–175`
- `J:rtl/int8/conv_kxk_int8.sv:27–28,278–310`

This is a useful hardware optimization because the runtime datapath avoids subtracting the zero point for every MAC.

It also makes correct padding essential. Padding must contain the integer representation of real zero, which is \(z_x\).

## 4.4 Activation implementation

Jose combines SiLU and output requantization inside the activation LUT.

\[
\operatorname{LUT}[q+128]
=
\operatorname{clip}
\left(
\operatorname{round}
\left(
\frac{\operatorname{SiLU}((q-z_{\mathrm{pre}})s_{\mathrm{pre}})}
{s_{\mathrm{out}}}
\right)+z_{\mathrm{out}},
-128,127
\right)
\]

The current quantization settings include:

```text
PRE_LO   = -4.0
ASYM_OUT = True
```

**Reference:** `J:scripts/int8/ekstrak_uji_int8.py:47–57,143–175`.

Restricting the lower preactivation range improves the effective resolution available to the important portion of SiLU. It introduces an intentional approximation that must be evaluated against the pretrained float model.

## 4.5 C3k2 implementation

**File:** `J:rtl/int8/c3k2_int8.sv`

Jose’s C3k2 implements the variant used at L2 and L4.

```text
                    ┌── y0 ─────────────────┐
Input → cv1 → split ┤                       │
                    └── y1 ──────────────┐  │
                         │               │  │
                         └→ cv1 → cv2 → Add │
                                         │  │
                         concat(y0,y1,z) ◄──┘
                                 │
                                cv2
                                 │
                               Output
```

The internal residual tensors use a shared activation scale and zero point.

\[
q_z=\operatorname{sat8}(q_{y1}+q_u-z_a)
\]

The implementation widens the intermediate addition to ten signed bits before saturation.

**References:**

- `J:rtl/int8/c3k2_int8.sv:4–20`
- `J:rtl/int8/c3k2_int8.sv:66–108`
- `J:rtl/int8/c3k2_int8.sv:111–146`

This module is valuable, but it implements a specific C3k2 topology.

**It cannot directly implement L6, L8, L13, L16, L19 or L22 by changing channel parameters alone.**

Those layers contain different internal computational graphs.

---

# 5. Simulation, numerical and physical evidence

## 5.1 Existing verification evidence

| Test | Recorded result | Evidence |
|---|---|---|
| INT8 AXI Backbone 64×64 | 4,096/4,096 L4 words correct | `E:modelsim_axis_backbone_int8_64.log:54` |
| INT8 AXI Backbone 64×64 | 1,024/1,024 L5 words correct | Same file, line 55 |
| AXI output TLAST | Zero errors on both outputs | Same file, lines 54–55 |
| Asymmetric C3k2 L2 post-synthesis netlist | 512/512 beats, zero mismatch | `E:xsim_netlist_c3k2_int8_L2_16_asimetris.log:10` |
| Full Backbone netlist simulation | Blocked by simulator instance limit | `E:xsim_netlist_backbone_penuh_batas_lisensi.log:1` |
| Asymmetric Backbone RTL | Reported bit-exact across tested configurations | `J:catatan/2026-12-22.md:79–83` |

The asymmetric C3k2 netlist result is particularly useful because it provides evidence extending beyond behavioral RTL simulation.

The full Backbone netlist simulation remained blocked by the Vivado simulator license limit of 50,000 instances versus 205,318 design instances.

## 5.2 Quantization accuracy

Jose evaluated the effect of quantizing L0–L5 while retaining floating-point computation for the remaining network.

The fixed-calibration evaluation used:

- 32 calibration images.
- 99 evaluation images.
- 438 reference float detections.
- Confidence threshold of 0.25.

**References:**

- `J:catatan/2026-12-22.md:14–15,28–46,93–106`
- `J:scripts/int8/uji_kalibrasi_int8.py:92–114`
- `E:kalibrasi_asimetris_tetap_vs_per_gambar_p9999.log:103–108`

### Recorded results at 640×640

| Quantization strategy | Recall against float | Precision against float | Mean matched IoU | L4 relative error |
|---|---:|---:|---:|---:|
| Symmetric, fixed P99.99 | 93.2% | 90.1% | 0.970 | 26.1% |
| Asymmetric, fixed maximum | 93.2% | 91.7% | 0.975 | 19.8% |
| **Asymmetric, fixed P99.99** | **94.5%** | **94.5%** | **0.983** | **14.3%** |
| Asymmetric, per-image P99.99 | 96.6% | 95.9% | 0.984 | 11.6% |

The fixed asymmetric P99.99 implementation reproduced 414 of the 438 reference detections.

### Recorded layer errors for the fixed asymmetric configuration

| Layer | Mean relative error against float |
|---|---:|
| L0 | 2.2% |
| L1 | 5.9% |
| L2 | 11.6% |
| L3 | 7.3% |
| L4 | 14.3% |
| L5 | 7.8% |

**Source:** `E:kalibrasi_asimetris_tetap_vs_per_gambar_p9999.log:103–105`.

These measurements support adopting Jose’s numerical architecture.

They also establish that bit-exact integer execution and float-model accuracy are separate verification requirements.

### Limitations

The 94.5% result measures agreement with float-model detections. It does not establish:

- COCO mAP.
- Fully quantized network accuracy.
- Accuracy at 160×160.
- Accuracy after quantizing attention.
- Accuracy after connecting the existing verified INT8 Head.

Those require separate measurements.

## 5.3 Kria physical deployment evidence

I inspected the routed asymmetric KV260 utilization and timing reports.

### Recorded Vivado implementation results

| Resource | Used | Available | Utilization | Remaining |
|---|---:|---:|---:|---:|
| CLB LUT | 89,040 | 117,120 | 76.02% | 28,080 |
| CLB registers | 68,828 | 234,240 | 29.38% | 165,412 |
| BRAM tiles | 130 | 144 | 90.28% | 14 |
| UltraRAM | 0 | 64 | 0% | 64 |
| DSP | 72 | 1,248 | 5.77% | 1,176 |

**Source:** `E:util_bitstream_backbone_int8_asimetris_kv260.rpt:36,41,109–114,125`.

### Timing

| Metric | Recorded result |
|---|---:|
| Device | xck26-sfvc784 |
| Design state | Routed |
| PL clock | 100 MHz |
| WNS | +1.806 ns |
| TNS | 0.000 ns |
| WHS | +0.010 ns |
| THS | 0.000 ns |

**Source:** `E:timing_bitstream_backbone_int8_asimetris_kv260.rpt:7–10,146,157–159,170`.

The hierarchical report attributes approximately 82,689 LUTs and 116 RAMB36 plus 22 RAMB18 primitives to the Backbone hierarchy.

**Source:** `E:util_hier_bitstream_backbone_int8_asimetris_kv260.rpt:25–31`.

These reports establish a routed physical implementation meeting its reported timing constraints.

### Board verification qualification

I accept the reported successful physical deployments as project status. The checked-in evidence has a narrower scope.

Jose’s branch contains the board test notebook and setup instructions, but the notebook has null execution counts and no recorded execution output.

**References:**

- `J:kria/uji_backbone_int8.ipynb:17,35,55,69,74–88`
- `J:kria/README.md:43–47,72–75`

The corresponding Backbone `.bit`, `.hwh`, checkpoint and calibration `.npy` files are absent from Jose’s tracked Git tree.

Our branch contains Head bitstream artifacts, but the checked-in benchmark CSV labels the hardware result `QUESTA_RTL_VERIFIED`.

**Reference:** `M:kria/benchmark_results.csv:1–3`.

Consequently, this audit can independently substantiate the routed implementation and recorded simulations. Board-level numerical results and measured inference latency should be captured in a future reproducible hardware validation record.

---

# 6. Numerical compatibility audit

## 6.1 Architecture comparison

| Property | Existing Backbone | Existing Neck | Jose INT8 | Verified Head |
|---|---|---|---|---|
| Activation format | Signed Q16.16 | Signed Q8.8 | Signed INT8 affine | Signed INT8 symmetric |
| Weight format | Q16.16 | Q8.8 | Signed INT8 | Signed INT8 |
| Activation scale | \(2^{-16}\) | \(2^{-8}\) | Per tensor | Per tensor |
| Activation zero point | 0 | 0 | Variable | 0 |
| Weight scale | Fixed | Fixed | Per output channel | Per output channel |
| Accumulator | 64-bit | 32-bit | 32-bit | 32-bit MAC |
| Bias | Q16.16 | Q8.8 | INT32, corrected | INT32 |
| Requantization | Fixed bit extraction | Fixed shift | Multiplier and shift | Multiplier and shift |
| Activation | Interpolated sigmoid-based SiLU | Fixed-point SiLU | Affine activation LUT | Symmetric activation LUT |
| Transport | Wide pixel streams | Wide pixel streams | Wide streams and AXI-Stream | Addressed activation RAM |

### Source references

**Existing Backbone**

- `M:rtl/conv_kxk.sv:75–81,179–205,213–225,264–269`
- `M:rtl/c3k2.sv:3–16`

**Existing Neck**

- `M:rtl/yolo_conv.v:12,46–67,125–143,156–207`
- `M:rtl/yolo_silu.v:13–41`

**Jose**

- `J:rtl/int8/conv_kxk_int8.sv:91–105,238–248,278–328`
- `J:scripts/int8/ekstrak_uji_int8.py:133–187`

**Head**

- `M:py/quantize.py:43–98`
- `M:rtl/conv_engine.v:236–239,261–312`
- `M:py/golden.py:6–8,19,71–98`

## 6.2 Signedness

Jose’s activations and Head activations are both signed INT8.

This is compatible at the storage level.

However, identical bytes can correspond to different real numbers.

For example, given an illustrative asymmetric tensor:

\[
s=0.02,\qquad z=-100
\]

the stored byte \(q=0\) represents

\[
(0+100)\times0.02=2.0
\]

For a symmetric Head tensor, byte zero represents real zero.

**Direct byte forwarding would corrupt the activation distribution.**

## 6.3 Scale and zero point

The verified Head expects the following input scales for its existing 160×160 pretrained reference.

| Input | Source layer | Shape CHW | Scale | Zero point |
|---|---|---|---:|---:|
| P3 | L16 | 64×20×20 | 0.03837663 | 0 |
| P4 | L19 | 128×10×10 | 0.03591413 | 0 |
| P5 | L22 | 256×5×5 | 0.09275934 | 0 |

**Source:** `M:PHASE_2A_PRETRAINED.md:52–64`.

These displayed values are rounded. Implementation should consume the full-precision values from:

```text
phase_2a/golden/160/quantization.json
```

The Head boundary requires:

\[
q_H=
\operatorname{sat8}
\left(
\operatorname{round}
\left(
(q_N-z_N)\frac{s_N}{s_H}
\right)
\right)
\]

where \(q_N\) is the Neck activation and \(q_H\) is the Head input.

### Recommended implementation

Prefer producing the Head’s exact target scale and zero point directly in the final L16, L19 and L22 output LUTs when feasible.

This avoids unnecessary intermediate quantization.

A configurable boundary requantizer should still exist in the integer reference and initial integration path. It provides an explicit, independently testable contract.

L16 and L19 also feed subsequent Neck operations. Their downstream consumers must either accept the forced symmetric scale or receive their own requantized copy.

The existing Head RTL and its parameter package can remain unchanged.

## 6.4 Accumulator width and bias

Jose’s convolution uses a signed 32-bit accumulator with the corrected bias included in the first accumulation step.

**Reference:** `J:rtl/int8/conv_kxk_int8.sv:241–245,309–315`.

The Head uses signed 32-bit accumulation followed by a widened 34-bit bias addition and 51-bit requantization product.

**Reference:** `M:rtl/conv_engine.v:261–307`.

These implementations cannot be considered interchangeable under arbitrary bias values.

For a conservative example, a dense 3×3 convolution with 256 input channels has at most 2,304 MAC terms per output.

Ignoring bias:

\[
2304\times128\times127=37,453,824
\]

That is safely within signed INT32.

However, Jose’s bias also contains input and preactivation zero-point corrections. These must be checked independently.

### Required export-time checks

For every output channel:

- Verify corrected bias fits signed INT32.
- Verify the worst-case partial and final accumulator ranges.
- Check multiplier representability.
- Check requantization product range.
- Reject exports that exceed the RTL arithmetic contract.

The existing Python reference already checks the resulting convolution accumulator against signed INT32.

**Reference:** `J:scripts/int8/ekstrak_uji_int8.py:119–130`.

That is useful runtime evidence for tested tensors. Static parameter-bound checks should be added before extending the architecture.

## 6.5 Rounding and saturation

Both INT8 architectures use a rounded arithmetic right shift resembling:

\[
q=\operatorname{clip}
\left(
\frac{A M+2^{SH-1}}{2^{SH}}
\text{ with floor division},
-128,127
\right)
\]

This operation rounds exact half-way cases toward positive infinity.

NumPy’s ordinary `round` uses ties-to-even.

The distinction matters for bit-exact verification.

### Important implementation discrepancy

Jose’s Python exporter permits shifts up to 63.

**References:**

- `J:scripts/int8/ekstrak_uji_int8.py:47,171–172`
- `J:rtl/int8/conv_kxk_int8.sv:245,321–325`

Jose’s RTL uses a signed 49-bit requantization intermediate and constructs the rounding offset using `49'sd1`.

A shift of 49 places the rounding bit in the signed sign position. Larger offsets exceed the vector width.

This is a **potential numerical correctness defect for large shifts**. Its effect on the existing deployed parameter set cannot be established because the deployed parameter files are absent from the tracked branch.

Our Head exporter limits shifts to 40.

**Reference:** `M:py/golden.py:19,47`.

### Recommendation

Initially constrain the extended INT8 exporter to a validated shift domain, preferably 1–40 if the resulting multiplier accuracy is acceptable.

Add directed tests for:

- Negative half-way values.
- Positive half-way values.
- Signed extrema.
- Saturation at −128 and +127.
- Maximum supported shifts.
- Multipliers near 65,535.

Do not change the verified Head’s rounding implementation.

## 6.6 Activation functions

The network requires multiple activation behaviors.

| Operation | Required behavior |
|---|---|
| Standard Conv | Conv + folded BN + SiLU |
| SPPF first projection | Linear convolution |
| SPPF final projection | SiLU convolution |
| Attention QKV | Linear convolution |
| Attention projection | Linear convolution |
| Attention positional encoding | Linear depthwise convolution |
| PSA FFN first projection | SiLU |
| PSA FFN second projection | Linear |
| Detect intermediate Conv | Existing Head LUT |
| Class output | Existing Head sigmoid conversion |

**References:**

- `U:nn/modules/block.py:225–237`
- `U:nn/modules/block.py:1299–1306,1320–1328,1364–1365`
- `M:py/quantize.py:65–94`

Jose’s convolution already provides a useful foundation for the linear and SiLU modes. A linear layer requires an explicitly generated identity or affine requantization LUT, consistent with its target output scale.

## 6.7 Tensor layout and packing

The project uses several representations.

| Context | Representation |
|---|---|
| PyTorch | NCHW |
| Stored individual feature maps | CHW |
| Jose RTL internal streams | Complete pixel with channels packed into a wide word |
| Jose AXI output | HWC, four INT8 channels per 32-bit word |
| Head activation memory | HWC, 16 INT8 channels per 128-bit word |
| Head host interface | 32-bit subwords |

Jose and the Head agree on channel zero occupying the least significant byte at their external packed boundaries.

**References:**

- `J:rtl/axis/axis_backbone_int8.v:4–10`
- `J:kria/siapkan_data_backbone_int8.py:31,65–73`
- `M:PHASE_2A_PRETRAINED.md:66–76`
- `M:PHASE_3A_LANE_OPTIMIZATION.md:29–39`

This simplifies transport integration.

### Existing concat ordering issue

Our existing concat module performs:

```verilog
data_out <= {data_a, data_b};
```

**Reference:** `M:rtl/yolo_concat.v:35`.

Under a channel-zero-in-the-low-byte convention, this places the channels of `data_b` before those of `data_a`.

For example, the L12 equivalent connects:

```text
data_a = upsampled L10
data_b = L6
```

**Reference:** `M:rtl/yolo_neck_fusion.v:88–95`.

The official model requires the concatenation order `[upsampled L10, L6]`.

Consequently, the current concat packing must be reconciled with the expected pretrained weight channel ordering. An independently generated channel-index test should establish the order before reuse.

## 6.8 Preprocessing incompatibility

This is an additional integration blocker.

The existing pretrained Head reference originates from square letterbox preprocessing.

**Reference:** `M:PHASE_2A_PRETRAINED.md:22–24`.

Jose’s Backbone exporter currently uses direct image resizing:

```python
Image.open(image).convert("RGB").resize((size, size))
```

**Reference:** `J:scripts/int8/ekstrak_uji_int8.py:330–344`.

It then quantizes RGB using a fixed scale of \(1/127\).

For a non-square source image, direct resizing and letterboxing present different images to the model.

### Required resolution

Use the same:

- Source image.
- RGB ordering.
- Letterbox transform.
- Padding value.
- Resize interpolation.
- Normalization.
- Input quantization.
- Coordinate reversal during decoding.

The existing Phase 2A letterbox pipeline should be the common preprocessing reference for the first end-to-end experiment.

---

# 7. Official pretrained YOLO26n layer mapping

I checked both the installed official model definition and the serialized module hierarchy in `phase_2a/yolo26n.pt`.

The checkpoint SHA-256 matches the recorded value:

```text
9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef
```

**References:**

- `M:PHASE_2A_PRETRAINED.md:7–13`
- `U:cfg/models/26/yolo26.yaml:8–13,19–52`

The official Nano scaling is:

```text
Depth multiplier  = 0.50
Width multiplier  = 0.25
Maximum channels  = 1024
```

The following dimensions are derived for input resolution 160×160.

## 7.1 Backbone L0–L10

| Layer | Official operation | Input → output channels | Output H×W | Existing implementation | Assessment |
|---|---|---:|---:|---|---|
| L0 | Conv 3×3 s2 | 3→16 | 80×80 | Jose INT8 Conv | Reuse |
| L1 | Conv 3×3 s2 | 16→32 | 40×40 | Jose INT8 Conv | Reuse |
| L2 | C3k2, simple Bottleneck, e=0.25 | 32→64 | 40×40 | Jose INT8 C3k2 | Reuse |
| L3 | Conv 3×3 s2 | 64→64 | 20×20 | Jose INT8 Conv | Reuse |
| L4 | C3k2, simple Bottleneck, e=0.25 | 64→128 | 20×20 | Jose INT8 C3k2 | Reuse |
| L5 | Conv 3×3 s2 | 128→128 | 10×10 | Jose INT8 Conv | Reuse |
| L6 | C3k2 with nested C3k | 128→128 | 10×10 | Q16.16 simple C3k2 | Replace topology |
| L7 | Conv 3×3 s2 | 128→256 | 5×5 | Q16.16 Conv | Use Jose INT8 Conv |
| L8 | C3k2 with nested C3k | 256→256 | 5×5 | Q16.16 simple C3k2 | Replace topology |
| L9 | SPPF, k5, n3, shortcut | 256→256 | 5×5 | Q8.8 SPPF | Correct |
| L10 | C2PSA, one PSA block | 256→256 | 5×5 | Q8.8 C2PSA | Reimplement attention |

**Official definition:** `U:cfg/models/26/yolo26.yaml:22–32`.

**RTL references:**

- L0–L5: `J:rtl/int8/backbone_l0_l5_int8.sv:47–100`
- L6–L8: `M:rtl/yolo_top.sv:107–185`
- L9: `M:rtl/yolo_top.sv:242–261`
- L10: `M:rtl/yolo_top.sv:263–283`

## 7.2 Neck L11–L22

| Layer | Official operation | Input → output channels | Output H×W | Existing RTL location | Assessment |
|---|---|---:|---:|---|---|
| L11 | Nearest upsample ×2 | 256→256 | 10×10 | `yolo_neck_fusion.v:73–83` | Reuse candidate |
| L12 | Concat L11, L6 | 256+128→384 | 10×10 | Lines 85–96 | Correct order and scales |
| L13 | C3k2 with C3k | 384→128 | 10×10 | Lines 98–115 | Replace configuration |
| L14 | Nearest upsample ×2 | 128→128 | 20×20 | Lines 158–168 | Reuse candidate |
| L15 | Concat L14, L4 | 128+128→256 | 20×20 | Lines 170–181 | Correct order and scales |
| L16 | C3k2 with C3k | 256→64 | 20×20 | Lines 183–200 | Replace configuration and width |
| L17 | Conv 3×3 s2 | 64→64 | 10×10 | Lines 232–246 | Replace sampler with Conv |
| L18 | Concat L17, L13 | 64+128→192 | 10×10 | Lines 248–259 | Correct dimensions and scales |
| L19 | C3k2 with C3k | 192→128 | 10×10 | Lines 261–278 | Replace configuration |
| L20 | Conv 3×3 s2 | 128→128 | 5×5 | Lines 310–320 | Replace sampler with Conv |
| L21 | Concat L20, L10 | 128+256→384 | 5×5 | Lines 322–333 | Correct order and scales |
| L22 | C3k2 with Bottleneck + PSA | 384→256 | 5×5 | Lines 335–352 | Correct topology and attention |

All existing RTL locations in this table refer to `M:rtl/yolo_neck_fusion.v`.

**Official definition:** `U:cfg/models/26/yolo26.yaml:34–50`.

## 7.3 Detection Head L23

| Property | Official model / verified implementation |
|---|---|
| Inputs | L16, L19, L22 |
| Channels | 64, 128, 256 |
| Dimensions at 160 | 20×20, 10×10, 5×5 |
| Detection classes | 80 |
| End-to-end | Enabled |
| reg_max | 1 |
| Detection path | One-to-one |
| Verified Head lanes | 16, 8 and 4 |
| Existing reference K | 100 |
| Box precision | INT16 with FB=5 |

**References:**

- `U:cfg/models/26/yolo26.yaml:8–10,52`
- `M:PHASE_2B_RTL_HEAD.md:9–25`
- `M:PHASE_3A_LANE_OPTIMIZATION.md:13–27`

Existing implementation:

```text
rtl/yolo26_head_core.v
rtl/conv_engine.v
rtl/det_post.v
rtl/topk_sorter.v
rtl/ram_tdp.v
```

**Decision: preserve these modules.**

---

# 8. Critical architectural discrepancies

## 8.1 L6 and L8 use the wrong C3k2 variant

The current Q16.16 `c3k2.sv` explicitly implements the variant used at L2 and L4.

**Reference:** `M:rtl/c3k2.sv:3–12`.

The existing top instantiates that same structure at L6 and L8.

**Reference:** `M:rtl/yolo_top.sv:107–185`.

The official module selects a different branch when `c3k=True`.

**Reference:** `U:nn/modules/block.py:1095–1105,1124–1127`.

### Actual checkpoint structure

| Layer | Outer hidden channels | Internal module |
|---|---:|---|
| L2 | 16 | Bottleneck |
| L4 | 32 | Bottleneck |
| L6 | 64 | C3k containing two Bottlenecks |
| L8 | 128 | C3k containing two Bottlenecks |
| L13 | 64 | C3k containing two Bottlenecks |
| L16 | 32 | C3k containing two Bottlenecks |
| L19 | 64 | C3k containing two Bottlenecks |
| L22 | 128 | Sequential Bottleneck and PSABlock |

The existing L6 and L8 also set the outer hidden channel count to one-quarter of the output channels.

The official later variants use one-half.

This prevents valid pretrained weight mapping regardless of the chosen numerical format.

## 8.2 L9 SPPF differs from the official model

The official SPPF performs:

```text
Input
  │
  ├──────────────────────────────────────────────┐
  │                                              │
  ▼                                              │
Linear 1×1 Conv                                  │
  │                                              │
  ├── y0                                         │
  └── MaxPool5 → y1 → MaxPool5 → y2 → MaxPool5 → y3
                    │
           Concat(y0,y1,y2,y3)
                    │
              1×1 Conv + SiLU
                    │
                   Add ◄─────────────────────────┘
                    │
                  Output
```

**Reference:** `U:nn/modules/block.py:225–237`.

Our implementation enables activation on its first convolution.

**Reference:** `M:rtl/yolo_sppf.v:54`.

Its final convolution drives the module output directly, omitting the required output residual.

**Reference:** `M:rtl/yolo_sppf.v:186–219`.

Other requirements include:

- Correct signed max-pooling semantics.
- Boundary padding corresponding to negative infinity for max pooling.
- Proper spatial alignment of all four branches.
- Requantization for residual addition.

The existing signed maximum comparator logic is a reuse candidate.

**Reference:** `M:rtl/yolo_maxpool2d.v:60–70,103–106`.

## 8.3 L10 requires genuine spatial attention

This is the most substantial missing operator.

The official attention module computes a multi-head spatial attention matrix using:

\[
A=\operatorname{softmax}
\left(
\frac{Q^TK}{\sqrt{d_k}}
\right)
\]

and applies the attention weights to the value tensor.

It also includes depthwise positional encoding and a final linear projection.

**Reference:** `U:nn/modules/block.py:1299–1306,1320–1328`.

Our current `yolo_attention.v` computes a per-channel product of Q and K, scales it, then multiplies V by that local value.

**Reference:** `M:rtl/yolo_attention.v:68–76,92–117`.

That operation lacks:

- Spatial QK matrix multiplication.
- Cross-position interaction.
- Proper key dimensions.
- Softmax normalization.
- The official attention weighting operation.

There is also a block-count discrepancy:

```verilog
.NUM_PSA(2)
```

**Reference:** `M:rtl/yolo_top.sv:268–276`.

The pretrained Nano checkpoint contains one PSABlock at L10.

### Actual L10 attention dimensions

At 160×160:

| Property | Value |
|---|---:|
| Feature map | 5×5 |
| Positions | 25 |
| Attention branch channels | 128 |
| Heads | 2 |
| Value dimension per head | 64 |
| Key/query dimension per head | 32 |
| Total attention scores | 1,250 |

The C2PSA outer structure splits the feature map into two 128-channel branches. One branch passes through the PSABlock, and both branches are concatenated and projected.

**Reference:** `U:nn/modules/block.py:1469–1488`.

At this resolution, implementing correct attention is manageable with a low-throughput, frame-buffered architecture.

## 8.4 L13, L16 and L19 have incorrect configuration

The current Neck implementation uses:

```verilog
.NUM_BLOCKS(2),
.C3K_MODE(0),
.ATTN_MODE(0)
```

**References:**

- `M:rtl/yolo_neck_fusion.v:102–109`
- `M:rtl/yolo_neck_fusion.v:187–194`
- `M:rtl/yolo_neck_fusion.v:265–272`

The official Nano model contains one outer C3k2 block with a nested C3k.

These are different graphs.

The existing `yolo_c3k2.v` contains alternative structural modes that can inform the new implementation.

**Reference:** `M:rtl/yolo_c3k2.v:9–11,39–41,91–132`.

However, its numerical datapath and configuration must be independently validated.

## 8.5 L16 produces the wrong number of channels

The current top declares:

```verilog
parameter int P3_CH = 128
```

**Reference:** `M:rtl/yolo_top.sv:5–8`.

The Neck then uses this same value for the L4 skip and the Small Head output.

**Reference:** `M:rtl/yolo_neck_fusion.v:6,15,27,184–211`.

The official architecture has different widths:

| Tensor | Channels |
|---|---:|
| L4 Backbone skip | 128 |
| L16 Head Small input | 64 |

The following concepts must be separated:

```text
L4_SKIP_CHANNELS = 128
L16_OUT_CHANNELS = 64
L19_OUT_CHANNELS = 128
L22_OUT_CHANNELS = 256
```

Changing the global `P3_CH` parameter to 64 would damage the Backbone skip interface.

## 8.6 L17 and L20 require pretrained stride-2 convolutions

The existing downsample module selects pixels and copies the input payload.

**Reference:** `M:rtl/yolo_conv_downsample.v:34–45`.

This is already documented in the Phase 1A findings.

**Reference:** `M:PHASE_1A_NECK.md:58–65`.

The official model requires:

- L17: 3×3 stride-2 learned convolution, 64→64.
- L20: 3×3 stride-2 learned convolution, 128→128.

Jose’s INT8 convolution provides the appropriate underlying operator.

## 8.7 L22 contains a second attention requirement

The official YAML specifies:

```text
C3k2 [1024, True, 0.5, True]
```

**Reference:** `U:cfg/models/26/yolo26.yaml:50`.

The final boolean enables the attention branch.

The official implementation gives attention priority in its internal module selection.

**Reference:** `U:nn/modules/block.py:1095–1105`.

The actual checkpoint confirms:

```text
L22
 └── m[0]
      ├── Bottleneck
      └── PSABlock
```

Our current Neck enables `ATTN_MODE`, which is directionally correct, but specifies two outer blocks and depends on the existing approximate attention implementation.

**Reference:** `M:rtl/yolo_neck_fusion.v:340–346`.

The new attention engine should be reusable across both L10 and L22.

---

# 9. Existing Q8.8 Neck numerical assessment

The previous functional tests establish valuable transport behavior.

They do not establish numerical correctness.

## 9.1 What Phase 1A proved

The existing report records:

- Expected input and output beat counts.
- Correct FIFO transport ordering.
- Successful periodic backpressure testing.
- Successful transaction-level concat checking.

**Reference:** `M:PHASE_1A_NECK.md:37–58`.

## 9.2 What Phase 1A actually observed numerically

All 11,264 emitted channel values were:

```text
0x7FFF
```

That is maximum positive signed Q8.8 saturation.

**Reference:** `M:PHASE_1A_NECK.md:59`.

This means the test could not establish spatial or channel-specific numerical correctness.

## 9.3 Synthetic parameters

The existing convolution initializes its weights and biases using deterministic synthetic positive values.

```verilog
weights[wi] = 16'sh0040 + ((wi % 5) * 16'sh0010);
biases[bi]  = 16'sh0010 * (bi + 1);
```

**Reference:** `M:rtl/yolo_conv.v:46–67`.

Multiple surrounding modules disable the configuration writes.

Examples:

- `M:rtl/yolo_c3k2.v:65`
- `M:rtl/yolo_sppf.v:63–65,215–217`
- `M:rtl/yolo_attention.v:60–62,156–158,245–247`

The current network therefore does not establish a mechanism for correctly loading all pretrained Neck parameters.

## 9.4 Accumulator overflow risk

The current Q8.8 convolution accumulates 16×16 signed products in a 32-bit signed variable.

**Reference:** `M:rtl/yolo_conv.v:125–143`.

A single full-range product can approach \(2^{30}\). Summing many products can exceed signed 32-bit range before the final saturation step.

The existing saturation logic operates after accumulation.

**Reference:** `M:rtl/yolo_conv.v:156–174`.

Overflow during accumulation cannot be corrected by subsequent saturation.

Repairing this architecture would require a range analysis based on the exported pretrained parameters, wider accumulators where necessary and an explicit rounding contract.

## 9.5 Streaming limitations

Two existing risks were already documented:

1. Small and Medium output `valid` depends on downstream readiness.
2. Some valid-only computational pipelines cannot stop when downstream FIFOs become full.

**Reference:** `M:PHASE_1A_NECK.md:61–65`.

The existing architecture also contains large frame-sized FIFOs.

**Reference:** `M:rtl/yolo_top.sv:210–240`.

These issues become increasingly important when integrating global attention and long-lived skip connections.

---

# 10. Head preservation and boundary integration

## 10.1 Existing verified results

The Head remains the strongest verified numerical component of our branch.

### Recorded Phase 2B results

| Checked quantity | Exact agreement |
|---|---:|
| ACT memory | 9,425 / 9,425 words |
| BOX memory | 2,100 / 2,100 words |
| Top-K detections | 100 / 100 rows |
| Head cycles | 1,375,049 |
| Simulation errors | 0 |
| Simulation warnings | 0 |

**Reference:** `M:PHASE_2B_RTL_HEAD.md:15–25`.

The RTL produced the two car detections recorded in the pretrained reference.

**Reference:** `M:PHASE_2B_RTL_HEAD.md:27–34`.

Phase 3A subsequently established equivalent results for all three tested lane configurations.

| Lanes | Cycles | ACT mismatches | BOX mismatches | Detection mismatches |
|---:|---:|---:|---:|---:|
| 16 | 1,375,049 | 0 | 0 | 0 |
| 8 | 2,559,624 | 0 | 0 | 0 |
| 4 | 4,928,774 | 0 | 0 | 0 |

**Reference:** `M:PHASE_3A_LANE_OPTIMIZATION.md:13–27`.

### Decision

Keep the 16-lane implementation as the initial Phase 3B reference.

Reducing lanes can be reconsidered after measuring actual integrated resource pressure. Phase 3A already established that reducing lanes increases cycle count and does not reduce the logical activation and weight byte requirements.

## 10.2 The existing bridge cannot be reused unchanged

The existing Q8.8 conversion performs:

```verilog
shifted = x >>> 8;
```

**Reference:** `M:rtl/yolo_top.sv:70–77`.

This converts Q8.8 to integer units with an implicit output scale of approximately one.

The verified Head expects scales around 0.038, 0.036 and 0.093 for its 160 reference.

The existing bridge therefore loses most of the useful input resolution.

It also assumes the incorrect 128-channel Small tensor.

**Reference:** `M:rtl/yolo_top.sv:349–356,417–435`.

## 10.3 Official Head packing contract at 160

| Tensor | Shape HWC | Payload bytes | 128-bit words | Internal base | 32-bit host base |
|---|---|---:|---:|---:|---:|
| L16 | 20×20×64 | 25,600 | 1,600 | 0 | 0 |
| L19 | 10×10×128 | 12,800 | 800 | 1,600 | 6,400 |
| L22 | 5×5×256 | 6,400 | 400 | 2,400 | 9,600 |
| **Total** | | **44,800** | **2,800** | | |

**References:**

- `M:PHASE_2A_PRETRAINED.md:70–76`
- `M:PHASE_3A_LANE_OPTIMIZATION.md:29–39`

The initial integration should use the existing Head host interface and its documented packing.

This avoids simultaneously debugging the entire network, a new bridge and the Head.

## 10.4 Important 640×640 memory addressing limitation

The existing Kria wrapper is configured for a larger allocation corresponding to the 320 Head reference:

```text
AAW   = 16
BAW   = 14
D_ACT = 37700
D_BOX = 8400
```

**Reference:** `M:rtl/yolo26_head_kria_top.v:3–14`.

At 640×640, the Head requires:

```text
ACT words = 150800
BOX words = 33600
AAW       = 18
BAW       = 16
```

**Reference:** `M:PHASE_2A_PRETRAINED.md:72–76`.

There is also an 18-bit 32-bit-word host address window.

**Reference:** `M:rtl/yolo26_head_axil.v:34,94–103`.

That window addresses at most 1 MiB per mapped region.

The complete 640 ACT allocation would require 2,412,800 bytes.

This does not prevent uploading the input feature maps alone, whose combined size is 716,800 bytes at 640. It does prevent assuming the full ACT workspace can be addressed through the current host window.

The 640 target will require a separate memory and addressing review while preserving the verified arithmetic.

---

# 11. Kria memory and resource feasibility

## 11.1 Existing implementation bottleneck

Jose’s routed 640 Backbone already consumes:

```text
76.02% LUT
90.28% BRAM
 5.77% DSP
 0.00% URAM
```

The critical constraints are LUTs and BRAM.

There is substantial DSP and UltraRAM capacity available.

A design that duplicates the existing streaming processing structure for every subsequent convolution would consume resources rapidly.

The Head also requires its own memories and control logic.

**A combined L0–L23 implementation should not be budgeted by assuming the remaining DSP count alone determines feasibility.**

## 11.2 Actual pretrained weight payload

I inspected the checkpoint’s serialized convolution parameter dimensions and counted the deployable convolution weights, using only the one-to-one Detect branches.

These are derived storage requirements assuming one byte per convolution weight.

| Layer group | INT8 convolution weight bytes |
|---|---:|
| L0–L5 | 221,360 |
| L6 | 86,016 |
| L7 | 294,912 |
| L8 | 344,064 |
| L9 | 163,840 |
| L10 | 246,912 |
| L13 | 118,784 |
| L16 | 33,792 |
| L17 | 36,864 |
| L19 | 94,208 |
| L20 | 147,456 |
| L22 | 459,904 |
| L23 one-to-one Head | 152,048 |
| **Total** | **2,400,160 bytes** |

This is approximately **19.20 Mbit** of raw INT8 convolution weights.

The independent count agrees closely with Jose’s engineering estimate of 19.27 Mbit.

**References:**

- Checkpoint provenance: `M:PHASE_2A_PRETRAINED.md:7–13`
- Jose estimate: `J:catatan/2026-12-22.md:116–120`
- Head weight payload: `M:PHASE_3A_LANE_OPTIMIZATION.md:43–53`

These totals exclude biases, requantization parameters, LUTs, alignment, memory fragmentation and activation storage.

## 11.3 Available on-chip storage

From the reported K26 resource counts:

| Memory resource | Available primitives | Raw capacity |
|---|---:|---:|
| BRAM36 | 144 | 663,552 bytes |
| URAM288 | 64 | 2,359,296 bytes |
| **Combined theoretical capacity** | | **3,022,848 bytes** |

The raw convolution weights alone account for approximately 79.4% of this theoretical combined capacity.

The theoretical capacity cannot be treated as a perfectly shared byte-addressable memory pool. Port requirements, width mapping, banking and placement reduce usable capacity.

## 11.4 Skip tensor requirements

These three long-lived tensors must be retained across substantial portions of the graph.

| Tensor | 160×160 | 320×320 | 640×640 |
|---|---:|---:|---:|
| L4 → L15 | 51,200 B | 204,800 B | 819,200 B |
| L6 → L12 | 12,800 B | 51,200 B | 204,800 B |
| L10 → L21 | 6,400 B | 25,600 B | 102,400 B |
| **Total** | **70,400 B** | **281,600 B** | **1,126,400 B** |

These are derived from the verified official tensor dimensions.

Additional storage is required for:

- L13 → L18.
- L16 and L19 Head inputs.
- Active convolution input and output tensors.
- C3k residual branches.
- Attention QKV and softmax workspace.
- Head input and intermediate activations.
- Weight loading and buffering.

## 11.5 Head memory growth

The existing 16-lane Head requires:

| Resolution | ACT memory | BOX memory | Head input payload |
|---|---:|---:|---:|
| 160 | 150,800 B | 4,200 B | 44,800 B |
| 320 | 603,200 B | 16,800 B | 179,200 B |
| 640 | 2,412,800 B | 67,200 B | 716,800 B |

**Source dimensions:** `M:PHASE_2A_PRETRAINED.md:72–76`.

The complete existing 160 Head logical memory requirement was reported as 341,928 bytes.

**Reference:** `M:PHASE_3A_LANE_OPTIMIZATION.md:43–53`.

The current Head memory architecture already distinguishes the ACT memory, which defaults to UltraRAM, from the other memories using block RAM.

**References:**

- `M:rtl/ram_tdp.v:20,40–44,59`
- `M:rtl/yolo26_head_core.v:98–139`

This is another reason to avoid combining Jose’s current 130-BRAM design and the Head without a new memory allocation strategy.

## 11.6 Attention storage scaling

At L10 and L22 the feature map is reduced by a factor of 32.

For two heads, the full attention matrix contains:

\[
2N^2,\qquad N=(S/32)^2
\]

| Resolution | Positions | Attention scores | Storage at 16 bits/score |
|---|---:|---:|---:|
| 160 | 25 | 1,250 | 2,500 B |
| 320 | 100 | 20,000 | 40,000 B |
| 640 | 400 | 320,000 | 640,000 B |

These are theoretical full-matrix storage requirements for one attention operation.

A row-wise implementation can substantially reduce the peak score workspace by processing one query position at a time.

This is preferable for the correctness-first FPGA implementation.

---

# 12. Approach A versus Approach B

## Approach A — Repair existing Q8.8 Neck

### Required work

1. Implement pretrained Neck weight extraction.
2. Correct Q8.8 weight and bias loading.
3. Resolve accumulator overflow.
4. Establish correct fixed-point rounding and saturation.
5. Correct L6 and L8 C3k2 topology.
6. Correct L9 SPPF.
7. Implement genuine attention.
8. Correct L13, L16 and L19 graph configurations.
9. Replace L17 and L20 pixel samplers.
10. Correct L22.
11. Separate Backbone and Head P3 widths.
12. Correct concatenation ordering.
13. Repair valid/ready and buffering behavior.
14. Replace the Q8.8-to-Head conversion.
15. Develop an independent numerical golden model.

### Advantages

- Existing top-level connections.
- Existing functional testbenches.
- Existing stream FIFO and bridge experience.
- Potentially useful additional activation precision in some operators.

### Disadvantages

- Significant unverified numerical behavior.
- Fixed-point scaling shared across widely different activation distributions.
- Twice the activation and weight storage of INT8 at equivalent tensor sizes.
- Multiple architectural discrepancies.
- Substantial duplicated verification work.
- No demonstrated pretrained end-to-end numerical accuracy.
- Another conversion boundary between Jose’s Backbone and the Head.

## Approach B — Extend Jose’s INT8 architecture

### Required work

1. Adopt verified INT8 primitive operations.
2. Standardize checkpoint and preprocessing.
3. Develop a complete integer graph reference.
4. Implement nested C3k and later C3k2 variants.
5. Implement general residual and concat requantization.
6. Extend convolution support to depthwise operations.
7. Implement SPPF.
8. Implement correct spatial attention.
9. Introduce DDR-backed tensor scheduling.
10. Produce Head-compatible output tensors.
11. Verify the new network incrementally.

### Advantages

- Existing L0–L5 pretrained integer implementation.
- Existing per-channel weight quantization.
- Existing asymmetric activation support.
- Existing fixed-calibration methodology.
- Existing bit-exact simulation evidence.
- Existing routed KV260 implementation.
- Reduced memory requirements.
- More consistent numerical methodology across the network.

### Disadvantages

- Later C3k2 variants still require implementation.
- Attention remains a substantial new operator.
- The current streaming architecture requires resource-oriented restructuring.
- Scale reconciliation must be explicit.
- Activation quantization introduces measurable accuracy loss.

## Comparative assessment

| Criterion | Approach A | Approach B |
|---|---|---|
| Existing pretrained evidence | Weak for Neck | Stronger for L0–L5 |
| Quantization methodology | Fixed Q8.8 | Calibrated affine INT8 |
| Existing integer reference | Incomplete | Available through L5 |
| Kria implementation evidence | Limited for Neck | Routed Backbone |
| Weight memory | Higher | Lower |
| Activation memory | Higher | Lower |
| Head integration | Requires conversion | Requires conversion |
| Correct C3k variants | Requires correction | Requires extension |
| Correct attention | Requires implementation | Requires implementation |
| Transport reuse | Higher | Moderate |
| Numerical verification risk | High | Lower |
| Recommended | No | **Yes** |

### Decision

Adopt **Approach B**.

Preserve the existing Q8.8 Neck as:

- A reference for intended graph connectivity.
- A source of reusable transport ideas.
- A regression target for previous functional work.
- An optional comparison architecture.

Avoid making its numerical repair a prerequisite for pretrained inference.

---

# 13. Recommended integration architecture

## 13.1 Overall structure

I recommend a heterogeneous Kria architecture with staged tensor execution.

```text
                    Kria Processing System
          ┌─────────────────────────────────────┐
          │ Image loading and preprocessing     │
          │ Parameter and calibration loading   │
          │ Layer scheduling                    │
          │ DDR buffer management               │
          │ Detection decoding and display      │
          └──────────────────┬──────────────────┘
                             │ AXI
                    ┌────────▼────────┐
                    │    PS DDR       │
                    │                 │
                    │ INT8 weights    │
                    │ Activations     │
                    │ Skip tensors    │
                    │ Attention data  │
                    └────────┬────────┘
                             │ AXI DMA / AXI memory
          ┌──────────────────▼──────────────────┐
          │         Programmable Logic          │
          │                                     │
          │  Reusable INT8 convolution engine   │
          │  Residual / requantization engine   │
          │  Upsample / concat / max-pooling    │
          │  C3k / C3k2 scheduling              │
          │  Attention engine                   │
          │                                     │
          │  Local BRAM / URAM working buffers  │
          └──────────────────┬──────────────────┘
                             │
                   L16 / L19 / L22
                             │
                 Head input requantization
                             │
              ┌──────────────▼──────────────┐
              │ Existing verified INT8 Head │
              │ Conv / Detect / Top-K       │
              └──────────────┬──────────────┘
                             │
                       Detection rows
```

This recommendation prioritizes:

1. Correct model execution.
2. Independent layer verification.
3. Resource feasibility.
4. Reproducibility.
5. Throughput optimization later.

## 13.2 Initial physical integration

The fastest low-risk physical integration path is to use the existing designs as separate overlays during development.

```text
Overlay A — Jose Backbone
    Input image
       ↓
    L0–L5
       ↓
    L4 and L5 saved in DDR / host buffers

Software or Overlay B — Remaining network
    L6–L22
       ↓
    L16, L19, L22

Overlay C — Existing Head
    Load calibrated Head inputs
       ↓
    Detection rows
```

This provides a practical way to establish component interoperability before solving simultaneous FPGA placement.

Overlay switching incurs latency and requires explicit preservation or restoration of data and parameters across reconfiguration. It is suitable for correctness testing.

The eventual integrated design should execute the scheduled network and the verified Head without requiring full FPGA reconfiguration between inference stages.

## 13.3 Reusable compute engine

Jose’s current convolution module specializes parameters at elaboration and loads parameter ROMs through `$readmemh`.

**Reference:** `J:rtl/int8/conv_kxk_int8.sv:41–45,91–105`.

This works well for isolated layers but becomes expensive when many complete layers are instantiated.

The long-term architecture should separate:

- Convolution arithmetic.
- Weight storage.
- Parameter storage.
- Tensor address generation.
- Layer scheduling.
- Activation lookup.

A reusable engine should eventually support:

| Capability | Requirement |
|---|---|
| Kernel | 1×1 and 3×3 |
| Stride | 1 and 2 |
| Dense convolution | Required |
| Depthwise convolution | Required |
| Input zero point | Runtime parameter |
| Weight base | Runtime address |
| Bias, multiplier and shift | Runtime parameter banks |
| Activation | Linear or SiLU LUT |
| Tensor dimensions | Runtime descriptors or a small set of supported configurations |
| Output placement | DDR-backed buffers |
| Partial accumulation | Retained across channel tiles |

This can reuse Jose’s verified arithmetic and reference equations while sequentially executing many layers.

### Memory allocation recommendation

| Memory | Suggested role |
|---|---|
| PS DDR | Persistent model parameters, complete tensors, long-lived skips |
| BRAM | Line buffers, FIFOs, local parameter banks and small scratch buffers |
| UltraRAM | Activation tiles, larger working buffers and reusable weight caches |
| Registers | MAC pipeline, control and short-lived arithmetic state |

The existing 640 streaming Backbone remains useful as an independent validated implementation. Whether to retain all of it in the final integrated image should depend on later utilization results.

## 13.4 Attention implementation strategy

The first correct implementation should use a frame-buffered, sequential attention calculation.

At 160:

1. Produce QKV using the required linear projection.
2. Split into two heads.
3. Store Q, K and V.
4. Compute one 25-element attention score row.
5. Apply scale \(1/\sqrt{32}\).
6. Perform stable softmax with maximum subtraction.
7. Apply the resulting weights to V.
8. Add depthwise positional encoding.
9. Apply the linear output projection.
10. Execute residual addition and FFN.
11. Requantize to the specified next-layer contract.

For early numerical integration, using higher precision internally for QK scores, softmax and weighted sums is appropriate.

The final bit widths should be selected using measured error against the pretrained float model.

A fully INT8 internal softmax is unnecessary as a first milestone.

The external feature-map interfaces can remain INT8 while selected internal computations use wider precision.

---

# 14. Proposed numerical specification

Before implementing additional RTL, establish a versioned tensor manifest for the complete network.

Each tensor should have:

```text
Tensor identifier
Producer layer
Consumer layers
Shape HWC
Signedness
Storage width
Scale
Zero point
Quantization convention
Memory order
Byte length
Alignment
Lifetime
```

Each convolution should additionally define:

```text
Input scale and zero point
Weight shape
Per-output-channel weight scales
Quantized weights
Corrected INT32 biases
Multiplier values
Shift values
Preactivation scale and zero point
Activation type
Output scale and zero point
Padding integer value
```

### Residual addition

The existing Jose residual is valid when the participating tensors share the same quantization parameters.

For arbitrary residual inputs:

\[
q_y=
\operatorname{sat8}
\left(
\operatorname{round}
\left[
\frac{s_a(q_a-z_a)+s_b(q_b-z_b)}{s_y}
\right]
+z_y
\right)
\]

The integer implementation must define exactly where rounding occurs.

### Concatenation

Concatenation is numerically trivial only when the participating tensors share compatible quantization parameters.

For the initial architecture:

1. Choose a common concat scale and zero point.
2. Requantize each incoming branch to that contract.
3. Concatenate in official channel order.
4. Feed the resulting tensor to the next convolution.

Later optimization could fold different branch scales into following convolution weights, subject to an independent accuracy and integer-equivalence assessment.

### Max pooling

For positive activation scales, signed integer comparison preserves the ordering of real values within a tensor.

No requantization is required between sequential max-pooling operations using the same tensor scale.

Boundary padding must implement the intended max-pool boundary semantics. Using the convolution zero point indiscriminately would be incorrect for negative-valued features.

---

# 15. Incremental verification and implementation plan

I recommend dividing Phase 3B into explicit acceptance gates.

## Phase 3B.0 — Freeze and reproduce the baseline

**Objective:** Establish immutable regression references.

Preserve:

```text
phase_2a/
phase_2b/
phase_3a/
phase_2a/yolo26n.pt
rtl/yolo26_head_core.v
rtl/conv_engine.v
rtl/det_post.v
rtl/topk_sorter.v
rtl/ram_tdp.v
```

Retain the existing 160 Head configuration.

Acceptance:

- Checkpoint hash matches.
- Phase 2B ACT matches all 9,425 words.
- BOX matches all 2,100 words.
- All 100 detection rows match.
- Existing cycle count remains reproducible.
- No Head arithmetic changes.

## Phase 3B.1 — Establish a common 160×160 reference

**Objective:** Remove preprocessing and model-version ambiguity.

Use:

```text
Checkpoint: phase_2a/yolo26n.pt
Image:      assets/gambar_tes.jpeg
Resolution: 160×160
Batch:      1
```

Generate independently recorded float features for all L0–L23 boundaries.

The most important checkpoints are:

| Layer | Expected CHW |
|---|---|
| L0 | 16×80×80 |
| L1 | 32×40×40 |
| L2 | 64×40×40 |
| L3 | 64×20×20 |
| L4 | 128×20×20 |
| L5 | 128×10×10 |
| L6 | 128×10×10 |
| L7 | 256×5×5 |
| L8 | 256×5×5 |
| L9 | 256×5×5 |
| L10 | 256×5×5 |
| L13 | 128×10×10 |
| L16 | 64×20×20 |
| L19 | 128×10×10 |
| L22 | 256×5×5 |

Acceptance:

- Exact shapes and graph connectivity.
- L16/L19/L22 float outputs reproduce Phase 2A.
- Identical letterbox metadata.
- Model and parameter provenance recorded.

## Phase 3B.2 — Reproduce Jose’s Backbone at 160

**Objective:** Establish the first verified integration boundary.

Tasks:

- Adopt Jose’s INT8 model and test infrastructure.
- Use the common checkpoint and preprocessing.
- Generate 160-specific fixed calibration.
- Record exact output scales and zero points.
- Run convolution, C3k2 and Backbone integer comparisons.
- Verify AXI transfer ordering and TLAST.

### Expected AXI transactions per frame

| Interface | Tensor | 32-bit words |
|---|---|---:|
| Input | 160×160 RGB, one word per pixel | 25,600 |
| L4 | 20×20×128 | 12,800 |
| L5 | 10×10×128 | 3,200 |

Acceptance:

- Zero integer mismatches.
- Exact output word counts.
- Correct TLAST on both outputs.
- No data loss under independent stalls.
- Successful consecutive frames.
- No accumulator overflow.
- Recorded per-layer float error.

Jose’s wrapper requires both output DMA receivers to be armed before feeding the input.

**Reference:** `J:rtl/axis/axis_backbone_int8.v:4–10,38–54`.

The wrapper also accepts an input TLAST signal without using it to validate frame length. Add explicit frame-length assertions or monitoring during verification.

## Phase 3B.3 — First complete mixed-execution inference

**Objective:** Obtain a complete pretrained inference pipeline before implementing every missing operator in RTL.

```text
Kria PL     L0–L5 INT8
               ↓
PS/CPU      L6–L22 pretrained float
               ↓
CPU         Existing Head input quantization
               ↓
Kria PL     Verified L23 INT8
               ↓
            Detection results
```

This is a useful system-integration milestone.

It exercises real Backbone outputs, the official remaining network and the existing verified Head together.

It should be labeled a **hybrid FPGA/CPU inference pipeline**.

Acceptance:

- Backbone tensors consumed with correct affine dequantization.
- L4 and L5 correctly injected into the official computational graph.
- L16/L19/L22 correctly quantized and packed.
- Head RTL results match the Head integer reference generated from these new tensors.
- Detection differences against the original float model are recorded.

The original two detections are useful regression observations, but exact reproduction of the old Phase 2B rows is not a valid requirement once the upstream Backbone activations change.

## Phase 3B.4 — Complete integer software reference

**Objective:** Establish the full L0–L23 numerical model before substantial new RTL development.

Implement and evaluate:

- Nested C3k.
- C3k2 with C3k.
- SPPF shortcut.
- C2PSA.
- Residual scale reconciliation.
- Concat scale reconciliation.
- Depthwise convolutions.
- Attention.
- L22 attention-specific C3k2.
- Head boundary requantization.

For every layer record:

- Absolute error.
- Relative L2 error.
- Cosine similarity.
- Saturation percentage.
- Maximum accumulator magnitude.
- Quantization parameters.
- Reference tensor checksum.

Acceptance:

- Complete integer inference executes successfully.
- Every layer matches the official graph dimensions.
- No silent arithmetic overflow.
- Final detections can be compared with the original float model.
- Accuracy degradation is characterized before committing to hardware.

## Phase 3B.5 — Implement L6–L8

Develop reusable INT8 implementations of:

```text
Bottleneck
C3k
C3k2 with nested C3k
```

Implement the full nested topology once and reuse it at:

```text
L6, L8, L13, L16, L19
```

Use Jose’s 3×3 stride-2 convolution for L7.

Verification order:

1. Individual convolution.
2. Bottleneck.
3. C3k.
4. C3k2.
5. L6.
6. L7.
7. L8.
8. L0–L8 integration.

Acceptance:

- Bit-exact comparison at every internal convolution boundary.
- Correct branch ordering.
- Correct residual arithmetic.
- Correct scale handling.
- No FIFO overflow or deadlock.

## Phase 3B.6 — Implement L9 SPPF

Required operations:

- Linear 1×1 projection.
- Three consecutive 5×5 max pools.
- Four-way channel concat.
- SiLU output projection.
- Output residual addition.

Use directed tests containing:

- All-negative feature maps.
- Single positive and negative impulses.
- Border impulses.
- Channel-specific tags.
- Saturated signed extrema.

Acceptance:

- Exact integer output versus the complete independent reference.
- Exact spatial alignment.
- Correct pooling boundaries.
- No accidental activation on the initial projection.

## Phase 3B.7 — Implement L10 attention

Start at five-by-five spatial resolution.

Verify each attention stage independently:

| Stage | Verification target |
|---|---|
| QKV projection | Integer tensor equality |
| Head split | Exact indexing |
| QK multiplication | Exact widened accumulation |
| Scaling | Defined fixed-point arithmetic |
| Softmax | Integer reference and float error |
| Weighted V | Defined accumulator precision |
| Positional encoding | Depthwise Conv equivalence |
| Projection | Integer convolution equivalence |
| Residual and FFN | Complete PSABlock comparison |
| C2PSA | Complete L10 output |

Acceptance:

- All 25 spatial positions participate in attention.
- Both heads are computed correctly.
- Integer RTL matches its defined reference.
- Numerical error against float is measured.
- The same attention primitive can be reused at L22.

## Phase 3B.8 — Implement top-down Neck L11–L16

Execution sequence:

```text
L10 → L11 → L12 ← L6
              ↓
             L13
              ↓
             L14 → L15 ← L4
                     ↓
                    L16
```

Acceptance:

- Exact nearest-neighbor spatial replication.
- Correct concat channel ordering.
- Correct scale reconciliation.
- L16 output exactly 64×20×20.
- Head-compatible P3 quantization.
- L13 retained for the later bottom-up branch.

## Phase 3B.9 — Implement bottom-up Neck L17–L22

Execution sequence:

```text
L16 → L17 → L18 ← L13
              ↓
             L19
              ↓
             L20 → L21 ← L10
                     ↓
                    L22
```

Acceptance:

- Learned convolutions at L17 and L20.
- Correct C3k2 topology.
- Correct L22 Bottleneck plus PSABlock.
- Exact L19 and L22 tensor dimensions.
- All three Head input tensors available and correctly quantized.

## Phase 3B.10 — Full integer RTL integration

**Objective:** Establish complete pretrained hardware computation at 160×160.

Verify:

1. Input image packing.
2. Every layer output.
3. Skip memory contents.
4. Attention workspace.
5. Head input packing.
6. Head start sequencing.
7. ACT memory.
8. BOX memory.
9. All detection rows.
10. Final coordinate mapping.

Acceptance:

- Zero mismatch against the complete integer software reference at every checked boundary.
- No arithmetic overflow outside explicitly defined saturation operations.
- No missing or duplicated transactions.
- No Head regression.
- Correct repeated-frame execution.
- Quantitative comparison against official float predictions.

## Phase 3B.11 — Physical Kria validation

After numerical simulation has passed, proceed to implementation and board validation as a separate authorized development task.

Record:

- Vivado version.
- Target part.
- Clock configuration.
- Routed LUT, FF, BRAM, URAM and DSP utilization.
- WNS, TNS, WHS and THS.
- Bitstream checksum.
- Hardware handoff checksum.
- Calibration checksum.
- Weight package checksum.
- Board output dumps.
- Integer-reference comparison.
- Measured latency.

Separate time measurements into:

- Preprocessing.
- Weight loading.
- DMA transfers.
- PL execution.
- CPU scheduling.
- Head execution.
- Detection decoding.
- Complete end-to-end latency.

## Phase 3B.12 — Scale to 320 and 640

Increase resolution only after the 160 implementation is reproducible.

| Target | Primary objective |
|---|---|
| 160×160 | Complete numerical correctness |
| 320×320 | Memory scaling and practical inference |
| 640×640 | Full-resolution model evaluation |
| Later optimization | Throughput, bandwidth and energy efficiency |

A new fixed calibration and memory-capacity review should accompany each resolution.

---

# 16. Proposed verification acceptance criteria

These are recommended engineering criteria for future phases, not measurements from the current repository.

| Verification category | Proposed acceptance |
|---|---|
| RTL versus integer golden | Zero mismatches |
| Pretrained model topology | Exact correspondence |
| Activation tensor shapes | Exact correspondence |
| Weight and bias loading | Exact checksum and layout |
| Accumulator overflow | Zero unintended overflow |
| Activation saturation | Measured and reviewed per layer |
| AXI word counts | Exact |
| TLAST | Exact |
| Backpressure | No loss, duplication or deadlock |
| Consecutive frames | Correct without intermediate global reset |
| Verified Head regression | Existing golden results preserved |
| Float-model agreement | Measured independently of integer equality |
| Board correctness | Exact board output versus integer golden |
| Performance | Recorded after correctness is established |

### Accuracy assessment

Use progressively broader datasets:

1. Existing `gambar_tes.jpeg`.
2. Additional images containing different object sizes and classes.
3. An independent calibration and evaluation split.
4. COCO validation evaluation when the complete pipeline is available.

Report separately:

- Float-versus-integer layer error.
- Detection agreement against float.
- Ground-truth accuracy metrics.
- RTL-versus-integer equality.

Avoid using a single successful image or a bit-exact arithmetic result as a substitute for model accuracy evaluation.

---

# 17. Risk register

| Priority | Risk | Consequence | Mitigation |
|---|---|---|---|
| Critical | Incorrect L6/L8 C3k2 topology | Incompatible pretrained parameters | Implement official nested C3k |
| Critical | Incorrect attention formula | Invalid L10 and L22 computation | Implement genuine spatial attention |
| Critical | Head input scale mismatch | Invalid detection results | Explicit requantization contract |
| Critical | L16 channel mismatch | Incorrect tensor memory layout | Separate skip and output widths |
| Critical | BRAM and LUT pressure | Integrated design fails to fit | Shared processing architecture and DDR |
| High | Synthetic Neck weights | Meaningless numerical inference | Pretrained export and checksum verification |
| High | Concat ordering | Incorrect convolution inputs | Channel-tag tests |
| High | Different image preprocessing | Incomparable reference outputs | Common letterbox pipeline |
| High | Excessive requantization shift | Incorrect integer output | Enforce verified shift range |
| High | Incorrect residual scales | Accumulating numerical error | General residual requantization |
| High | Missing fixed calibration package | Irreproducible deployment | Version calibration artifacts |
| High | Valid-only pipeline overflow | Frame corruption | Buffered scheduling and backpressure validation |
| High | Head memory at 640 | Addressing and capacity failure | Separate scaling architecture review |
| Medium | Board evidence incomplete | Unverified physical numerical behavior | Capture board dumps and executed notebook |
| Medium | Throughput estimates treated as measurements | Misleading performance claims | Instrument actual hardware execution |

---

# 18. Deliverable structure for the next development phase

A future implementation can be organized without disturbing the verified Head.

```text
rtl/
├── int8/
│   ├── conv_kxk_int8.sv
│   ├── c3k2_int8.sv
│   ├── backbone_l0_l5_int8.sv
│   ├── bottleneck_int8.sv
│   ├── c3k_int8.sv
│   ├── c3k2_c3k_int8.sv
│   ├── requant_int8.sv
│   ├── residual_int8.sv
│   ├── concat_int8.sv
│   ├── maxpool_int8.sv
│   ├── sppf_int8.sv
│   ├── depthwise_int8.sv
│   ├── attention_int8.sv
│   ├── psa_block_int8.sv
│   └── c2psa_int8.sv
│
├── axis/
│   └── ...
│
├── integration/
│   ├── tensor_controller.sv
│   ├── parameter_loader.sv
│   └── head_input_adapter.sv
│
└── Existing verified Head files

scripts/
└── int8/
    ├── existing Jose quantization tools
    ├── export_yolo26n.py
    ├── calibrate_yolo26n.py
    ├── golden_yolo26n.py
    └── compare_layers.py

phase_3b/
├── manifest/
├── calibration/
├── reference_160/
├── integer_160/
├── simulation/
└── hardware/
```

These are proposed future filenames. No such files were created during this audit.

---

# 19. Final recommendation

The project is ready to move from isolated component verification toward pretrained system integration.

The most productive next milestone is:

## Phase 3B.1 — Common pretrained reference and Jose INT8 Backbone verification at 160×160

The immediate development sequence should be:

1. Preserve the verified Head and historical regression packages.
2. Integrate Jose’s INT8 components selectively.
3. Standardize preprocessing and pretrained checkpoint provenance.
4. Reproduce L0–L5 at 160×160.
5. Establish a complete hybrid Backbone–software Neck–hardware Head inference path.
6. Implement the remaining official graph incrementally using reusable INT8 operators.
7. Introduce DDR-backed execution and genuine attention.
8. Verify complete integer inference before optimizing FPGA throughput.

The existing Q8.8 Neck should remain available for historical comparison and integration reference. Its current numerical and architectural issues make it a poor foundation for the primary pretrained inference path.

**The architectural objective should be one correct YOLO26n computational graph, one explicitly defined numerical contract per tensor, one reusable FPGA computation infrastructure, and the existing verified Detection Head.**

---

### Read-only audit confirmation

- No files modified.
- No files created.
- No branches switched.
- No merges or cherry-picks performed.
- No synthesis or implementation executed.
- No existing Head files changed.
- Existing untracked `sim/test32/` and `tb/tb_yolo_top.sv.bak` remained untouched.
- Current branch remains `marco/phase3b-int8-integration` at `2bbebf5`.

All recommended implementation work remains proposed.
