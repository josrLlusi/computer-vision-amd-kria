"""Freeze parameters for the L5 RTL fixture. No PyTorch is needed for replay."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

D = Path(__file__).resolve().parent
B = D.parent
ROOT = B.parent
MODEL = ROOT / 'phase_2a/yolo26n.pt'
REF = B / 'reference'
MIX = B / 'mixed_inference/features'
BB = B / 'backbone_int8'
PARAMS = D / 'parameters'
sys.path.insert(0, str(ROOT / 'scripts/int8'))
os.environ.update(YOLO_AUTOINSTALL='false', YOLO_OFFLINE='true', OPENBLAS_NUM_THREADS='1')

import numpy as np
import torch
import ekstrak_uji_int8 as jose


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def graph():
    """(output tensor, operator, ordered operands, checkpoint path or split index)."""
    nodes = []

    def op(name, kind, inputs, arg=None):
        nodes.append((name, kind, inputs, arg))
        return name

    def conv(name, x, path=None):
        return op(name, 'conv', [x], path or name)

    def nested(layer, x):
        a = conv(layer + '.cv1', x)
        left = op(layer + '.split0', 'split', [a], 0)
        right = op(layer + '.split1', 'split', [a], 1)
        c = layer + '.m.0'
        main = conv(c + '.cv1', right)
        for j in range(2):
            block = f'{c}.m.{j}'
            h = conv(block + '.cv1', main)
            y = conv(block + '.cv2', h)
            main = op(block + '.add', 'add', [main, y])
        bypass = conv(c + '.cv2', right)
        inner = op(c + '.cat', 'cat', [main, bypass])
        tail = conv(c + '.cv3', inner)
        outer = op(layer + '.cat', 'cat', [left, right, tail])
        return conv(layer, outer, layer + '.cv2')

    l6 = nested('L6', 'L5')
    l7 = conv('L7', l6)
    l8 = nested('L8', l7)
    levels = [conv('L9.cv1', l8)]
    for j in range(1, 4):
        levels.append(op(f'L9.pool{j}', 'pool', [levels[-1]], 'L9.m'))
    cat = op('L9.cat', 'cat', levels)
    op('L9', 'add', [l8, conv('L9.cv2', cat)])
    return nodes


@torch.no_grad()
def float_boundaries(model, folder):
    """Validate expanded topology against the official unfused FP32 graph."""
    x = torch.from_numpy(np.load(folder / 'L5.npy'))[None]
    tensors = {'L5': x}
    for name, kind, inputs, arg in graph():
        args = [tensors[key] for key in inputs]
        if kind in ('conv', 'pool'):
            y = model.get_submodule(arg[1:])(args[0])
        elif kind == 'split':
            y = args[0].chunk(2, 1)[arg]
        elif kind == 'cat':
            y = torch.cat(args, 1)
        elif kind == 'add':
            y = args[0] + args[1]
        else:
            raise ValueError(kind)
        tensors[name] = y
    for i in range(6, 10):
        x = model[i](x)
        np.testing.assert_array_equal(x[0].numpy(), np.load(folder / f'L{i}.npy'), strict=True)
        torch.testing.assert_close(tensors[f'L{i}'], x, atol=0, rtol=0)
    return {key: t[0].numpy() for key, t in tensors.items()}


def factors(scales, target):
    """Use a common shift for a single rounding after the weighted sum."""
    ratios = np.array(scales) / target
    shift = min(40, int(np.floor(np.log2(65535 / max(ratios)))))
    assert shift >= 1
    m = np.rint(ratios * (1 << shift)).astype(np.int64)
    assert 1 <= min(m) and max(m) <= 65535
    return dict(m=m.tolist(), shift=shift)


def export_conv(layer, name, a, si, zi):
    c = torch.nn.utils.fusion.fuse_conv_bn_eval(layer.conv, layer.bn)
    w, bias = c.weight.detach().double().numpy(), c.bias.detach().double().numpy()
    k, stride = c.kernel_size[0], c.stride[0]
    assert c.groups == 1 and c.dilation == (1, 1) and c.padding == (k//2, k//2)
    assert c.kernel_size == (k, k) and k in (1, 3) and c.stride == (stride, stride)
    assert stride == (2 if name == 'L7' else 1)
    silu = isinstance(layer.act, torch.nn.SiLU)
    assert silu == (name != 'L9.cv1') and (silu or isinstance(layer.act, torch.nn.Identity))
    # Jose uses a symmetric pre-code for linear Conv. Its LUT rescales without SiLU.
    extra = {}
    if not silu:
        so, zo = jose.out_range(jose.conv_float(a, w, bias, k, stride))
        extra = dict(s_out=so, zo=zo)
    p = jose.calib(a, w, bias, k, stride, si, use_silu=silu, zi=zi, **extra)
    sw = np.maximum(np.abs(w).max(axis=(1, 2, 3)), 1e-12) / 127
    ratio = si * sw / p['s_mid']
    assert np.all(np.abs(p['b_q']) < 2**31)
    assert np.all((p['sh'] >= 1) & (p['sh'] <= 40))
    assert np.all((p['m'] > 0) & (p['m'] <= 65535))
    assert np.all(np.abs(ratio * (2.0 ** p['sh']) - p['m']) <= 0.5)
    assert -128 <= p['zp'] <= 127 and np.abs(p['w_q']).max() <= 127
    jose.write_params(p, str(PARAMS / name) + '.', quiet=True)
    data = dict(kernel=k, stride=stride, weights_oihw=w.shape, weight_scales=sw.tolist(),
                pre_scale=p['s_mid'], pre_zero=p['zp'], activation='SiLU' if silu else 'linear')
    return (p['s_out'], p['zo']), data


def export():
    from ultralytics import YOLO
    torch.set_num_threads(2)
    torch.manual_seed(0)
    jose.pakai_kalibrasi(None)
    jose.AMAX_PCT, jose.PRE_LO, jose.ASYM_OUT = 99.99, -4.0, True
    for directory in (REF, BB, MIX.parent):
        for line in (directory / 'SHA256SUMS').read_text().splitlines():
            checksum, filename = line.split()
            assert sha(directory / filename) == checksum, filename
    prev = json.loads((BB / 'metrics.json').read_text())
    assert sha(MODEL) == prev['checkpoint_sha256']
    assert sha(Path(jose.__file__)) == prev['exporter_sha256']
    q5 = np.load(MIX / 'L5_rtl.npy')
    np.testing.assert_array_equal(q5, np.load(BB / 'vectors/L5.npy'), strict=True)
    assert q5.shape == (128, 10, 10) and q5.dtype == np.int8
    l5 = prev['layers']['L5']
    s5, z5 = l5['scale'], l5['zero_point']
    np.testing.assert_array_equal(((q5.astype(np.float64)-z5)*s5).astype(np.float32),
                                  np.load(MIX / 'L5.npy'), strict=True)
    model = YOLO(str(MODEL)).model.eval().model
    for i in (6, 8):
        m = model[i].m
        assert len(m) == 1 and type(m[0]).__name__ == 'C3k'
        assert len(m[0].m) == 2 and all(b.add for b in m[0].m)
    assert model[9].n == 3 and model[9].add and all(model[i].f == -1 for i in range(6, 10))
    assert (model[9].m.kernel_size, model[9].m.stride, model[9].m.padding) == (5, 1, 2)
    fp = float_boundaries(model, MIX)
    PARAMS.mkdir(exist_ok=True)
    np.save(D / 'L5.npy', q5)
    plan = []
    domains = {}

    def emit(name, kind, inputs, domain, shape, **kwargs):
        scale, zero = domain
        assert -128 <= zero <= 127 and np.isfinite(scale) and scale > 0
        domains[name] = domain
        plan.append(dict(name=name, op=kind, inputs=inputs, scale=scale, zero=zero,
                         shape_chw=shape, **kwargs))

    emit('L5', 'input', [], (s5, z5), q5.shape)
    for name, kind, inputs, arg in graph():
        src = inputs[0]
        data = {}
        if kind == 'conv':
            domain, data = export_conv(model.get_submodule(arg[1:]), name,
                                       fp[src].astype(np.float64), *domains[src])
            data['module'] = arg
        elif kind == 'add':
            domain = jose.out_range(fp[name].astype(np.float64))
            data = factors([domains[key][0] for key in inputs], domain[0])
        elif kind == 'cat':
            domain = domains[src] if all(domains[i] == domains[src] for i in inputs) else (
                jose.out_range(*(fp[i].astype(np.float64) for i in inputs)))
            aligned = []
            for j, key in enumerate(inputs):
                if domains[key] != domain:
                    dst = f'{name}.rq{j}'
                    emit(dst, 'requant', [key], domain, fp[key].shape,
                         **factors([domains[key][0]], domain[0]))
                    key = dst
                aligned.append(key)
            inputs = aligned
        else:
            domain = domains[src]
            if kind == 'split':
                data = dict(index=arg)
        emit(name, kind, inputs, domain, fp[name].shape, **data)

    convs = [node for node in plan if node['op'] == 'conv']
    assert len(convs) == 21 and sum(np.prod(n['weights_oihw']) for n in convs) == 888832
    manifest = dict(version=1, checkpoint_sha256=sha(MODEL), exporter_sha256=sha(Path(jose.__file__)),
                    input_sha256=sha(D / 'L5.npy'), calibration='Phase 3B.3 FP32 from RTL L5, P99.99',
                    pre_lo=jose.PRE_LO, parameters={p.name:sha(p) for p in sorted(PARAMS.glob('*.hex'))},
                    nodes=plan)
    (D / 'plan.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print(f'{len(plan)} tensor nodes, {len(convs)} convolutions, {len(manifest["parameters"])} HEX files')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(YOLO_CONFIG_DIR=tmp, MPLCONFIGDIR=tmp)
        export()
