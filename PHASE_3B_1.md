# Phase 3B.1 — Common YOLO26n FP32 reference

**Complete at 160×160. No blockers.** All 24 layer outputs were captured in one CPU evaluation pass using the Phase 2A checkpoint and preprocessing.

## Selective import

All 19 new files matched their Git blobs at `e5b982429f107ae4d49845a004d78ef56f81bc16`.

- RTL and AXI modules in `rtl/int8/` and `rtl/axis/`
- Python tools in `scripts/int8/`, `scripts/studi_int8.py` and `kria/siapkan_data_backbone_int8.py`
- Testbenches in `tb/int8/` and `tb/tb_axis_conv.sv`, plus the three corresponding `sim/run_sim_{int8,axis_int8,axis}.do` scripts

No branch merge, changes to existing RTL or Head files, additional operators, synthesis or RTL simulation.

## Reference and checks

`phase_3b/generate_reference.py` verified the checkpoint, image and adapter hashes against `phase_2a/golden/run.json`. It used `phase_2a/yolo26n.pt` and `py/ultra_adapter.py` with batch 1 and the original `assets/gambar_tes.jpeg`.

The 501×399 image (H×W) was resized to 160×127 using linear interpolation and a ratio of 160/501. Centered letterboxing added 16 pixels left, 17 right and none vertically, with padding value 114 and auto sizing disabled. RGB bytes were normalized to FP32 by dividing by 255.

The [reference manifest](phase_3b/reference/manifest.json) records all shapes, input connections, layouts, preprocessing, versions and source hashes. All layer outputs were finite FP32 values. Graph connections and feature dimensions passed the Phase 3B.1 checks.

| Saved output | Shape | Phase 2A comparison |
|---|---|---|
| `input_rgb.npy` | 160×160×3 HWC | Byte-exact RGB |
| `input_fp32.npy` | 1×3×160×160 NCHW | Verified against normalized RGB |
| `L0.npy` through `L22.npy` | CHW | L16, L19 and L22 byte-exact against P3, P4 and P5 |
| `L23.npy` | 300×6 | All decoded Detect rows byte-exact against `predictions.npy` before confidence filtering |

The imported scripts retain their original resize behavior. For this image, use `--image phase_3b/reference/input_rgb.png --size 160` with image-based imports. The lossless PNG was checked through Pillow against the same RGB bytes.

## Reproduction

Run from the repository root with a new output directory. The saved reference checksums passed.

```sh
.venv/bin/python -B phase_3b/generate_reference.py /tmp/yolo26n-3b1-replay
(cd phase_3b/reference && sha256sum --check SHA256SUMS)
```
