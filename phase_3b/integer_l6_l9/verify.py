"""Compare saved integer boundaries to an independent calculation and both FP32 paths."""
import json
import os
import tempfile

import numpy as np

import export as ex
import integer

D = ex.D


def score(actual, reference):
    actual, reference = actual.astype(np.float64), reference.astype(np.float64)
    assert actual.shape == reference.shape and np.isfinite(actual).all() and np.isfinite(reference).all()
    error = np.abs(actual - reference)
    norm = np.linalg.norm(reference)
    return dict(relative_l2=np.linalg.norm(error)/norm, mae=error.mean(), max_abs=error.max(),
                rmse=np.sqrt(np.mean(error**2)), cosine=np.vdot(actual, reference)/(np.linalg.norm(actual)*norm))


def nearest(n, sh):
    divisor = 2 ** sh
    q, r = np.divmod(n, divisor)
    return q + (r * 2 >= divisor)


def directed():
    for s in range(1, 41):
        half = 1 << (s-1)
        a = np.array([-3*half, -half-1, -half, -half+1, half-1, half, 3*half], dtype=np.int64)
        np.testing.assert_array_equal(integer.rounded(a, s), [-1, -1, 0, 0, 0, 1, 2])
    np.testing.assert_array_equal(integer.sat(np.array([-129,-128,127,128])), [-128,-128,127,127])
    x = np.full((1, 5, 5), -120, dtype=np.int8)
    x[0, 0, 0] = -40
    want = np.full_like(x, -120)
    want[0, :3, :3] = -40
    np.testing.assert_array_equal(integer.pool(x), want)
    # Rounding two terms individually would give two instead of one.
    one = np.ones((1, 1, 1), dtype=np.int8)
    np.testing.assert_array_equal(integer.merge([one,one], [0,0], [1,1], 1, 0)[0], one)
    np.testing.assert_array_equal(integer.merge([one,one], [-120,-120], [3,3], 1, 0)[0], one*127)
    np.testing.assert_array_equal(integer.merge([one,one], [120,120], [3,3], 1, 0)[0], -128*one)


def check_conv(node, x, src, model):
    p = integer.load_params(node)
    layer = model.get_submodule(node['module'][1:])
    f = ex.torch.nn.utils.fusion.fuse_conv_bn_eval(layer.conv, layer.bn)
    w, b = f.weight.detach().double().numpy(), f.bias.detach().double().numpy()
    sw = np.array(node['weight_scales'])
    np.testing.assert_array_equal(np.rint(w / sw[:,None,None,None]).clip(-127,127), p['w_q'])
    unit = src['scale'] * sw
    ratio = unit / node['pre_scale']
    bias = np.rint(b / unit + node['pre_zero'] / ratio).astype(np.int64)
    np.testing.assert_array_equal(p['b_q'], bias - src['zero'] * p['w_q'].sum((1,2,3)))
    np.testing.assert_array_equal(p['m'], np.rint(ratio * (2 ** p['sh'])))
    # im2col in centered coordinates gives a second integer path with real-zero borders.
    k, s = p['k'], p['s']
    centered = x.astype(np.int64) - src['zero']
    padded = np.pad(centered, ((0,0),(k//2,k//2),(k//2,k//2)))
    win = np.lib.stride_tricks.sliding_window_view(padded, (k,k), axis=(1,2))[:,::s,::s]
    c, h, width = node['shape_chw']
    columns = win.transpose(0,3,4,1,2).reshape(-1,h*width)
    acc = (p['w_q'].reshape(c,-1) @ columns).reshape(c,h,width) + bias[:,None,None]
    raw = nearest(acc * p['m'][:,None,None], p['sh'][:,None,None])
    pre = raw.clip(-128,127)
    # Reconstruct the unclipped activation table for saturation accounting only.
    t = (np.arange(-128,128) - node['pre_zero']) * node['pre_scale']
    if node['activation'] == 'SiLU':
        t = ex.jose.silu(t)
    unclipped = np.rint(t / node['scale']).astype(np.int64) + node['zero']
    np.testing.assert_array_equal(p['lut'], unclipped.clip(-128,127))
    y = p['lut'][pre+128]
    np.testing.assert_array_equal(y, ex.jose.run(x, p))
    return y, dict(acc=acc, rounded=raw, pre=pre), integer.counts(unclipped[pre+128])


def main():
    directed()
    from ultralytics import YOLO
    ex.torch.set_num_threads(2)
    model = YOLO(str(ex.MODEL)).model.eval().model
    plan = json.loads((D/'plan.json').read_text())
    assert ex.sha(ex.MODEL) == plan['checkpoint_sha256']
    refs = {key: ex.float_boundaries(model, folder) for key, folder in
            [('phase_3b_1', ex.REF), ('phase_3b_3', ex.MIX)]}
    outputs, specs, rows, checked = {}, {}, {}, []
    stats = json.loads((D/'integer_stats.json').read_text())

    def verify(name, a, dtype):
        path = integer.GOLD / (name + '.npy')
        actual = np.load(path)
        assert actual.dtype == dtype
        np.testing.assert_array_equal(actual, a, err_msg=name)
        checked.append(path.name)

    for n in plan['nodes']:
        key, op, src = n['name'], n['op'], n['inputs']
        xs = [outputs[k] for k in src]
        extra = {}
        row = {}
        if op == 'input':
            y = np.load(ex.BB / 'vectors/L5.npy')
        elif op == 'conv':
            y, extra, row['lut_clips'] = check_conv(n, xs[0], specs[src[0]], model)
            assert stats[key]['pre_clips'] == integer.counts(extra['rounded'])
        elif op in ('requant','add'):
            weighted = np.zeros_like(xs[0], dtype=np.int64)
            for k, x, m in zip(src, xs, n['m']):
                assert m == round(specs[k]['scale'] / n['scale'] * (2**n['shift']))
                weighted += m*x.astype(np.int64) - m*specs[k]['zero']
            raw = nearest(weighted, n['shift']) + n['zero']
            y = raw.clip(-128,127)
            extra = dict(weighted=weighted, rounded=raw)
            assert stats[key]['clips'] == integer.counts(raw)
        elif op == 'split':
            start = n['index'] * n['shape_chw'][0]
            y = xs[0][start:start+n['shape_chw'][0]]
        elif op == 'cat':
            y = np.vstack(xs)
        elif op == 'pool':
            y = np.empty_like(xs[0])
            for i,j in np.ndindex(y.shape[1:]):
                y[:,i,j] = xs[0][:,max(0,i-2):i+3,max(0,j-2):j+3].max(axis=(1,2))
        else:
            raise ValueError(op)
        for suffix, value in extra.items():
            verify(key+'.'+suffix, value, np.int8 if suffix == 'pre' else np.int32)
        verify(key, y, np.int8)
        assert list(y.shape) == n['shape_chw']
        outputs[key], specs[key] = y.astype(np.int8), n
        for version, fp in refs.items():
            target = fp[src[0] if op == 'requant' else key]
            row[version] = score((y.astype(np.int64)-n['zero'])*n['scale'], target)
        rows[key] = row
        if key in ('L6','L7','L8','L9'):
            print(key, *(f"{row[v]['relative_l2']:.5%}" for v in refs))
    assert sorted(checked) == sorted(path.name for path in integer.GOLD.glob('*.npy'))
    layers = {}
    for layer in ['L6', 'L7', 'L8', 'L9']:
        names = [k for k in specs if k.split('.')[0] == layer]
        summary = dict(max_abs_acc=max(max(abs(stats[k]['acc_min']), stats[k]['acc_max'])
                                       for k in names if specs[k]['op'] == 'conv'))
        for stage, kind, data, field in [('pre', 'conv', stats, 'pre_clips'),
                                         ('lut', 'conv', rows, 'lut_clips'),
                                         ('concat_align', 'requant', stats, 'clips'),
                                         ('residual', 'add', stats, 'clips')]:
            events = [data[k][field] for k in names if specs[k]['op'] == kind]
            if events:
                counts = {f: sum(event[f] for event in events) for f in ['low', 'high', 'total']}
                counts['percent'] = 100 * (counts['low'] + counts['high']) / counts['total']
                summary[stage] = counts
        layers[layer] = summary
    report = dict(layers=layers, directed_checks='PASS', fp32_replays_exact=list(refs), checked_arrays=len(checked),
                  mismatches=0, tensors=rows)
    (D/'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(f'PASS: {len(checked)} arrays checked with zero mismatches')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(YOLO_CONFIG_DIR=tmp, MPLCONFIGDIR=tmp)
        main()
