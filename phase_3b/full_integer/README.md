# Frozen YOLO26n runner at 160×160

Run from the repository root in the existing environment with assertions enabled. The output directory must be new.

```bash
.venv/bin/python -B phase_3b/full_integer/run.py assets/gambar_tes.jpeg --out /tmp/yolo26n-result
```

Replace the image argument with any OpenCV-readable color image. The runner writes 100 ranked integer rows, decoded JSON with range counts, and an annotated JPEG. It needs the earlier parameter exports and their checksum manifests. It does not load a checkpoint or use fixture feature maps for prediction.

## Computation

- [run.py](run.py) applies the fixed 160×160 centered RGB letterbox with linear interpolation and padding 114. The shorter side has a minimum dimension of one pixel. [engine.py](engine.py) computes the INT8 input as `(127*pixel + 127)//255`. It uses the saved L0–L5 vectors, then executes the [L6–L9](../integer_l6_l9/plan.json), [L10](../integer_l10/plan.json) and [L11–L22](../integer_neck/plan.json) plans using live skip tensors. The saved P3–P5 conversion tables and offsets are checked against Phase 2A.
- [frozen_head.py](frozen_head.py) decodes the existing 16-lane program and RAM images, checks their round trip, and uses [the integer golden kernels](../../py/golden.py) and two-stage top-100 selection. HWC words place channel zero in the low byte. Rows hold four signed quarter-pixel corners, a score divided by 65,535 and a COCO class index.
- Inference from RGB bytes through ranked rows is integer. Initialization computes diagnostic lookup tables from the saved scales, checking every entry against the packed LUT. Only saved LUTs drive predictions. Resizing, display coordinates, confidence, comparisons and floating controls are outside the integer kernels. No calibration occurs.
- Clip counts compare rounded values with representable limits before saturation. A value exactly on a rail is in range. The counts cover individual conversion sites, so the same activation may contribute at multiple stages. L0–L22 accumulators include folded bias. Head MACs precede bias. The software checks signed 32-bit partial-sum bounds, the existing attention and requantization bounds, and Head signed 34-bit bias sums and 51-bit rounded products.

## Reproduction

```bash
D=phase_3b/full_integer
.venv/bin/python -B "$D/frozen_head.py"
# Use the installed, licensed Questa environment for this step.
bash "$D/simulate.sh"
.venv/bin/python -B "$D/verify_original.py"
bash "$D/evaluate.sh" --coco "$HOME/project_comvis/datasets/coco"
.venv/bin/python -B "$D/check_results.py"
```

The first command prepares vectors using Phase 3B.4C. The simulator uses the unchanged RTL and the frozen Phase 2A program. The original-image check independently recomputes the input from JPEG, compares L0–L22, both L4/L5 AXI capture frames with TLAST and P3–P5, then compares freshly computed RAM and rows to the saved golden and RTL dumps. That check also works with the included dumps without running simulation.

The evaluation reads [sample.json](sample.json) from an extracted COCO root with `images/val2017/` or a local validation ZIP under `images/`. [sample.py](sample.py) selected 20 distinct images before inference. In archive order it assigned each image the first still-unfilled category in the script with a non-crowd annotation. Complete local ZIP members passed length and CRC checks. Each JPEG is pinned by SHA-256. No category metadata enters the model or matching. The script can regenerate the list from the same archive and annotation file. The included list is sufficient for evaluation.

[evaluate.py](evaluate.py) first reproduces all 300 FP32, 100 Phase 2A INT8 and 100 mixed original rows. The new controls use the same CPU checkpoint and verified letterbox. INT8 Head uses FP32 L0–L22. Mixed uses integer software L4/L5, the Phase 3B.3 PyTorch graph and the frozen integer Head. Only the original image has a new RTL run. The evaluator checkpoints after each image. Shell timeouts include a two-second kill grace within the 900 and 600 second budgets.

[Per-image gallery](evaluation/README.md) · [Aggregate data](evaluation/summary.json) · [Original comparison](original.json) · [Original operator checks](original_ranges.json)

To check the delivered files before regenerating timed logs, run `(cd phase_3b/full_integer && sha256sum --quiet -c SHA256SUMS)`. Timing and simulator logs vary on reruns.
