"""Replay captured AXI L4/L5 through the official L6-L22 and frozen Phase 2A Head."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BB = HERE.parent / 'backbone_int8'
REF = HERE.parent / 'reference'
GOLD = ROOT / 'phase_2a/golden/160'
MODEL = ROOT / 'phase_2a/yolo26n.pt'
HEAD = HERE / 'head'
FEATURES = HERE / 'features'
os.environ.update(YOLO_AUTOINSTALL='false', YOLO_OFFLINE='true', OPENBLAS_NUM_THREADS='1')
sys.path.insert(0, str(ROOT / 'py'))

import numpy as np
import torch
import golden as g
import quantize as q
from ultra_adapter import UltraHead


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def capture(key, params):
    # Each accepted AXI word is printed MSB first. Channel zero is in the low byte.
    source = BB / 'rtl_results' / f'axis_{key}.txt'
    words, flags = zip(*(line.split() for line in source.read_text().splitlines()))
    c, h, w = params['shape_chw']
    n = c * h * w // 4
    assert len(words) == 2 * n and all(len(word) == 8 for word in words)
    assert list(flags) == (['0'] * (n - 1) + ['1']) * 2
    payload = b''.join(bytes.fromhex(word)[::-1] for word in words)
    frames = np.frombuffer(payload, dtype=np.int8).reshape(2, h, w, c)
    np.testing.assert_array_equal(frames[0], frames[1])
    raw = BB / 'rtl_results' / f'{key}.txt'
    assert payload == b''.join(bytes.fromhex(line)[::-1] for line in raw.read_text().splitlines())
    a = frames[0].transpose(2, 0, 1).copy()
    np.save(FEATURES / f'{key}_rtl.npy', a)
    x = ((a.astype(np.float64) - params['zero_point']) * params['scale']).astype(np.float32)
    np.save(FEATURES / f'{key}.npy', x)
    return x, dict(source=str(source.relative_to(ROOT)), sha256=digest(source), frame=0,
                   equal_frames=2, raw_match=True, words_per_frame=n, scale=params['scale'],
                   zero_point=params['zero_point'], shape_chw=a.shape)


@torch.no_grad()
def graph(net, inputs):
    cache = {i: torch.from_numpy(a.copy()).unsqueeze(0) for i, a in inputs.items()}
    routes = {12: [11, 6], 15: [14, 4], 18: [17, 13], 21: [20, 10]}
    outputs = {}
    for i in range(6, 23):
        layer = net.model[i]
        sources = layer.f if isinstance(layer.f, list) else [layer.f]
        parents = [j if j >= 0 else i + j for j in sources]
        assert layer.i == i and parents == routes.get(i, [i - 1])
        args = [cache[j] for j in parents]
        cache[i] = layer(args if isinstance(layer.f, list) else args[0])
        a = cache[i][0].numpy().copy()
        assert np.isfinite(a).all() and a.dtype == np.float32
        outputs[i] = a, parents
    assert net.model[23].f == [16, 19, 22]
    return outputs


def main():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    metrics = load(BB / 'metrics.json')
    config = load(GOLD.parent / 'run.json')
    assert digest(MODEL) == config['checkpoint'] == metrics['checkpoint_sha256']
    assert digest(REF / 'input_rgb.png') == metrics['input_png_sha256']
    for directory in (BB, REF, GOLD.parent):
        for line in (directory / 'SHA256SUMS').read_text().splitlines():
            sha, name = line.split()
            assert sha == digest(directory / name), name
    FEATURES.mkdir(exist_ok=True)
    model = UltraHead(str(MODEL))
    results = dict(checkpoint_sha256=digest(MODEL), captures={}, layers={}, head_inputs={}, frozen={})
    inputs = {}
    for i in (4, 5):
        key = f'L{i}'
        inputs[i], results['captures'][key] = capture(key, metrics['layers'][key])
    # Control run proves routing by reproducing every saved FP32 boundary.
    control = graph(model.net, {i: np.load(REF / f'L{i}.npy') for i in (4, 5)})
    mixed = graph(model.net, inputs)
    for i, (a, parents) in mixed.items():
        key = f'L{i}'
        ref = np.load(REF / f'{key}.npy')
        np.testing.assert_array_equal(control[i][0], ref, strict=True, err_msg=key)
        assert a.shape == ref.shape
        delta = a.astype(np.float64) - ref
        rel = np.linalg.norm(delta) / np.linalg.norm(ref.astype(np.float64))
        results['layers'][key] = dict(shape_chw=a.shape, parents=parents, relative_l2=rel,
                                      fp32_control_exact=True)
        np.save(FEATURES / f'{key}.npy', a)
        print(key, a.shape, parents, f'{rel:.6%}')

    stats = load(GOLD / 'quantization.json')['stats']
    meta = load(GOLD / 'meta.json')
    assert stats['s_in'] == load(GOLD / 'detections.json')['s_in']
    assert (meta['L'], meta['FB'], meta['maxdet'], model.nc) == (16, 5, 100, 80)
    feats = [mixed[i][0].astype(np.float64) for i in model.det.f]
    # No call to calibrate. Use the original saved statistics for every Head layer.
    program = q.build_program(model.head, stats, feats, model.nc, FB=meta['FB'], lanes=meta['L'])
    for j, (a, scale) in enumerate(zip(feats, stats['s_in'])):
        key = f'P{j+3}'
        raw = np.rint(a / scale)
        y = q.quantize_input(a, scale)
        np.testing.assert_array_equal(y, g.read_tensor(program.act_init, program.in_base[j], *a.shape, 16))
        np.save(FEATURES / f'{key}_int8.npy', y.astype(np.int8))
        results['head_inputs'][key] = dict(layer=model.det.f[j], scale=scale, zero_point=0,
            shape_chw=a.shape, elements=a.size, low_clips=int((raw < -128).sum()),
            high_clips=int((raw > 127).sum()), rounded_range=[int(raw.min()), int(raw.max())],
            quantization_relative_l2=np.linalg.norm(scale * y - a) / np.linalg.norm(a))
        print(key, results['head_inputs'][key])
    act, box = g.golden_layers(program)
    rows = g.post(act, box, program, meta['maxdet'])
    written = g.write_files(program, str(HEAD), rows, act, box)
    assert all(meta[k] == v for k, v in written.items()) and meta['in_base'] == program.in_base
    (HEAD / 'meta.json').write_bytes((GOLD / 'meta.json').read_bytes())
    for filename in ['prog.hex', 'wgt.hex', 'par.hex', 'lut.hex', 'sig.hex', 'meta.json']:
        assert (HEAD / filename).read_bytes() == (GOLD / filename).read_bytes(), filename
        results['frozen'][filename] = digest(GOLD / filename)
    assert digest(HEAD / 'act_init.hex') != digest(GOLD / 'act_init.hex')
    results['quantization_sha256'] = digest(GOLD / 'quantization.json')
    (HERE / 'metrics.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(YOLO_CONFIG_DIR=tmp, MPLCONFIGDIR=tmp)
        main()
