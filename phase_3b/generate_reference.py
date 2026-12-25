"""Capture the Phase 2A YOLO26n forward pass at all 24 layer boundaries."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GOLD = ROOT / "phase_2a/golden"
WEIGHTS = ROOT / "phase_2a/yolo26n.pt"
IMAGE = ROOT / "assets/gambar_tes.jpeg"
SIZE = 160
sys.path.insert(0, str(ROOT / "py"))
os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true", OPENBLAS_NUM_THREADS="1")

import cv2
import numpy as np
from PIL import Image
import torch
from ultra_adapter import UltraHead


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture(model, bgr):
    arrays = {}
    layers = model.net.model
    routes = {12: [-1, 6], 15: [-1, 4], 18: [-1, 13], 21: [-1, 10], 23: [16, 19, 22]}
    if len(layers) != 24 or layers[-1] is not model.det:
        raise ValueError("Expected YOLO26n L0–L23 ending in Detect")

    def record(module, inputs, output):
        if module.i == 0:
            arrays["input_fp32"] = inputs[0].detach().cpu().numpy().copy()
        # Detect returns (decoded predictions, auxiliary outputs) in eval mode.
        if module is model.det and isinstance(output, tuple):
            output = output[0]
        if output.shape[0] != 1 or output.dtype != torch.float32:
            raise ValueError(f"Unexpected output at L{module.i}")
        arrays[f"L{module.i}"] = output[0].detach().cpu().numpy().copy()

    hooks = []
    try:
        for i, layer in enumerate(layers):
            if layer.i != i or layer.f != routes.get(i, -1):
                raise ValueError(f"Unexpected graph connection at L{i}")
            hooks.append(layer.register_forward_hook(record))
        _, meta = model.features(bgr, SIZE)
    finally:
        for hook in hooks:
            hook.remove()
    arrays["input_rgb"] = meta.pop("rgb")
    return arrays, meta


def validate(arrays, meta):
    gold = GOLD / str(SIZE)
    geometry = json.loads((gold / "detections.json").read_text())["geometry"]
    if dict(meta, shape=list(meta["shape"])) != geometry:
        raise ValueError("Letterbox geometry differs from Phase 2A")
    channels = [16, 32, 64, 64, 128, 128, 128, 256, 256, 256, 256, 256,
                384, 128, 128, 256, 64, 64, 192, 128, 128, 384, 256]
    sides = [80, 40, 40, 20, 20, 10, 10, 5, 5, 5, 5, 10, 10, 10, 20, 20,
             20, 10, 10, 10, 5, 5, 5]
    for i, (c, side) in enumerate(zip(channels, sides)):
        if arrays[f"L{i}"].shape != (c, side, side):
            raise ValueError(f"Incorrect shape at L{i}")
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Non-finite tensor")
    rgb = arrays["input_rgb"]
    np.testing.assert_array_equal(arrays["input_fp32"], rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255)
    matches = {"input_rgb": "input_rgb.npy", "L16": "P3_fp32.npy", "L19": "P4_fp32.npy",
               "L22": "P5_fp32.npy", "L23": "predictions.npy"}
    for key, filename in matches.items():
        expected = np.load(gold / filename, allow_pickle=False)
        np.testing.assert_array_equal(arrays[key], expected, strict=True, err_msg=key)
    return matches


def generate(out):
    run = json.loads((GOLD / "run.json").read_text())
    for path, expected in [(WEIGHTS, run["checkpoint"]), (IMAGE, run["image"]),
                           (ROOT / "py/ultra_adapter.py", run["code"]["ultra_adapter.py"])]:
        if sha256(path) != expected:
            raise ValueError(f"Phase 2A source mismatch: {path}")
    torch.set_num_threads(2)
    torch.manual_seed(0)
    cv2.setNumThreads(1)
    model = UltraHead(str(WEIGHTS))
    arrays, meta = capture(model, cv2.imread(str(IMAGE)))
    matches = validate(arrays, meta)
    h, w = meta["shape"]
    rh, rw = round(h * meta["r"]), round(w * meta["r"])
    import ultralytics

    manifest = {
        "sources_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in
                           (WEIGHTS, IMAGE, ROOT / "py/ultra_adapter.py", Path(__file__).resolve())},
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "ultralytics": ultralytics.__version__, "numpy": np.__version__,
                        "opencv": cv2.__version__, "device": "cpu", "mode": "eval", "batch": 1},
        "preprocessing": {
            "geometry": meta, "target_hw": [SIZE, SIZE], "resized_hw": [rh, rw],
            "letterbox": {"auto": False, "stride": 32, "center": True, "scale_fill": False,
                          "scaleup": True, "interpolation": "cv2.INTER_LINEAR", "padding_value": 114,
                          "left": meta["left"], "top": meta["top"], "right": SIZE - rw - meta["left"],
                          "bottom": SIZE - rh - meta["top"]},
            "color": "BGR to RGB", "normalization": "float32 / 255.0",
        },
        "phase_2a_exact_matches": matches,
        "tensors": {},
    }
    out.mkdir(parents=True, exist_ok=False)
    # A lossless input for the imported scripts that read RGB images with Pillow.
    Image.fromarray(arrays["input_rgb"]).save(out / "input_rgb.png")
    with Image.open(out / "input_rgb.png") as image:
        np.testing.assert_array_equal(np.asarray(image.convert("RGB").resize((SIZE, SIZE))), arrays["input_rgb"])
    for key, a in arrays.items():
        np.save(out / f"{key}.npy", a, allow_pickle=False)
        entry = {"file": f"{key}.npy", "shape": a.shape, "dtype": str(a.dtype)}
        if key.startswith("L"):
            layer = model.net.model[int(key[1:])]
            entry.update(module=type(layer).__name__, **{"from": layer.f})
        if key == "L23":
            entry.update(layout="rows,fields", columns=["x1", "y1", "x2", "y2", "confidence", "class_id"],
                         coordinates="letterbox pixels", filtering="all Detect rows before confidence threshold")
        else:
            entry["layout"] = {"input_rgb": "HWC", "input_fp32": "NCHW"}.get(key, "CHW")
        manifest["tensors"][key] = entry
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    (out / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.name}\n" for p in sorted(out.iterdir())))
    print(f"Saved L0–L23 to {out}. Exact Phase 2A matches: {', '.join(matches)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=HERE / "reference",
                        help="New output directory (must not already exist)")
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(YOLO_CONFIG_DIR=tmp, MPLCONFIGDIR=tmp)
        generate(parser.parse_args().output)
