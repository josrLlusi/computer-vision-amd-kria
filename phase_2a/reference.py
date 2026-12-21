"""Referensi CPU YOLO26n. Selalu gunakan direktori keluaran baru."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
from importlib.metadata import distributions
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'py'))
os.environ.update(YOLO_AUTOINSTALL='false', YOLO_OFFLINE='true', OPENBLAS_NUM_THREADS='1')
import cv2
import numpy as np
import torch
import golden as g
import quantize as q
from ultra_adapter import UltraHead

CONF, K, FB, LANES = 0.25, 100, 5, 16
WEIGHTS = HERE / 'yolo26n.pt'
IMAGE = ROOT / 'assets/gambar_tes.jpeg'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=lambda x: x.tolist()) + '\n')


def params(u, program, stats):
    result = []
    for i, layer in enumerate(program.layers):
        scale, j = divmod(i, 8)
        branch = 'box' if j < 3 else 'cls'
        if j >= 3:
            j -= 3
        weights = u.head[branch][scale][j]['w'].reshape(layer.cout, -1)
        sw = np.maximum(np.abs(weights).max(axis=1), 1e-12) / 127
        pre, post = stats[branch][scale][j]
        output = (max(pre, 1e-9)/127 if layer.act else
                  (2.0**-FB if layer.sat16 else stats['s_cls']))
        after = max(post, 1e-9)/127 if layer.act else output
        result.append(dict(index=i, scale=scale+3, branch=branch,
                           input_scale=stats['s_in'][scale] if j == 0 else result[-1]['post_scale'],
                           weight_scale=sw, pre_scale=output, post_scale=after,
                           bias=layer.bias, multiplier=layer.mult, shift=layer.shift,
                           w_base=layer.w_base, par_base=layer.par_base, lut_base=layer.lut_base))
    return result


def detections(rows, meta, names):
    h, w = meta['shape']
    items = []
    for x1, y1, x2, y2, score, cls in rows:
        if score <= CONF:
            continue
        xy = np.array([x1, y1, x2, y2])
        box = (xy - [meta['left'], meta['top']]*2) / meta['r']
        items.append(dict(id=int(cls), name=names[int(cls)], confidence=float(score),
                          xyxy=np.clip(box, 0, [w, h]*2), letterbox_xyxy=xy))
    return items


def generate(u, bgr, n, dest):
    from ultralytics.engine.results import Results
    dest.mkdir()
    # Tangkap masukan Detect dan keluaran resmi dalam forward yang sama.
    outputs = []
    def save_output(module, inputs, output):
        pred = output[0] if isinstance(output, tuple) else output
        outputs.append(pred.detach().cpu().numpy()[0].copy())
    handle = u.det.register_forward_hook(save_output)
    try:
        feats, meta = u.features(bgr, n)
    finally:
        handle.remove()
    rows, = outputs
    assert rows.shape[1] == 6 and np.isfinite(rows).all()
    np.save(dest/'predictions.npy', rows)
    np.save(dest/'input_rgb.npy', meta.pop('rgb'))
    program, info = q.quantize_head(u.head, feats, u.nc, FB=FB, lanes=LANES)
    stats = info['st']
    act, box = g.golden_layers(program)
    integer = g.post(act, box, program, K)
    rtl = g.write_files(program, str(dest), integer, act, box)
    dump(dest/'meta.json', dict(rtl, maxdet=K, n_rows=len(integer), in_base=program.in_base))
    dump(dest/'quantization.json', dict(stats=stats, layers=params(u, program, stats)))
    for i, f in enumerate(feats):
        assert f.shape == (64 << i, n >> (3+i), n >> (3+i))
        np.save(dest/f'P{i+3}_fp32.npy', f.astype(np.float32))
        fq = q.quantize_input(f, stats['s_in'][i]).astype(np.int8)
        np.save(dest/f'P{i+3}_int8.npy', fq)
        np.testing.assert_array_equal(fq, g.read_tensor(program.act_init, program.in_base[i], *f.shape, LANES))
        for key in ('float_cls', 'float_box'):
            np.save(dest/f'P{i+3}_{key}.npy', info[key][i])
    fp = detections(rows, meta, u.names)
    ref = q.float_post(info['float_box'], info['float_cls'], K)
    above = ref[ref[:,4] > CONF]
    actual = rows[rows[:,4] > CONF]
    np.testing.assert_allclose(above, actual, atol=0.002, rtol=1e-5)
    int8 = detections(q.dequant_rows(integer), meta, u.names)
    for name, items in [('fp32', fp), ('int8', int8)]:
        boxes = np.array([[*d['xyxy'],d['confidence'],d['id']] for d in items], dtype=np.float32).reshape(-1,6)
        result = Results(bgr.copy(), path=str(IMAGE), names=u.names, boxes=torch.from_numpy(boxes))
        annotated = result.plot(line_width=2)
        assert cv2.imwrite(str(dest/f'{name}.png'), annotated)
    summary = dict(size=n, geometry=meta, shapes=[f.shape for f in feats],
                   s_in=stats['s_in'], s_cls=stats['s_cls'], fp32=fp, int8=int8)
    dump(dest/'detections.json', summary)
    print(n, len(fp), len(int8), stats['s_in'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    out = parser.parse_args().output.resolve()
    if 'sha256:'+digest(WEIGHTS) != json.loads((HERE/'source.json').read_text())['digest']:
        raise ValueError('SHA-256 checkpoint tidak cocok')
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    cv2.setNumThreads(1)
    bgr = cv2.imread(str(IMAGE))
    u = UltraHead(str(WEIGHTS))
    assert u.nc == 80 and u.det.end2end and u.det.reg_max == 1
    dump(out/'run.json', dict(python=platform.python_version(), image=digest(IMAGE),
         checkpoint=digest(WEIGHTS), classes=u.names, from_layers=u.det.f, strides=u.det.stride,
         device='cpu', conf=CONF, K=K, FB=FB, LANES=LANES,
         code={p.name:digest(p) for p in [Path(__file__), ROOT/'py/ultra_adapter.py',
                                            ROOT/'py/quantize.py', ROOT/'py/golden.py']}))
    versions = sorted(f"{p.metadata['Name']}=={p.version}" for p in distributions())
    assert torch.version.cuda is None and not torch.backends.cuda.is_built()
    assert not any(v.lower().startswith(('nvidia-', 'cuda-', 'triton==')) for v in versions)
    (out/'requirements.txt').write_text('\n'.join(versions) + '\n')
    for n in (160,320,640):
        generate(u, bgr, n, out/str(n))
    (out/'SHA256SUMS').write_text(''.join(f'{digest(p)}  {p.relative_to(out)}\n'
        for p in sorted(out.rglob('*')) if p.is_file()))


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(YOLO_CONFIG_DIR=tmp, MPLCONFIGDIR=tmp)
        main()
