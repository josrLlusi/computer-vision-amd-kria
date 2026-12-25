"""Integer-only replay from plan.json, L5.npy and parameter HEX files."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parents[1] / 'scripts/int8'))
import ekstrak_uji_int8 as jose

PARAMS = D / 'parameters'
GOLD = D / 'golden'


def load_params(node):
    def read(suffix, dtype):
        raw = bytes.fromhex((PARAMS / (node['name'] + '.' + suffix + '.hex')).read_text())
        return np.frombuffer(raw, dtype=dtype).astype(np.int64)

    w = read('w', 'i1').reshape(node['weights_oihw'])
    b, m, sh = read('b', '>i4'), read('m', '>u2'), read('s', 'u1')
    lut = read('lut', 'i1')
    assert b.shape == m.shape == sh.shape == (len(w),) and lut.shape == (256,)
    assert np.abs(w).max() <= 127 and (m > 0).all() and 1 <= sh.min() <= sh.max() <= 40
    return dict(w_q=w, b_q=b, m=m, sh=sh, lut=lut, zi=int(read('pad', 'i1').item()),
                k=node['kernel'], s=node['stride'])


def rounded(x, shift):
    return (x + (1 << (shift - 1))) >> shift


def counts(raw):
    return dict(low=int((raw < -128).sum()), high=int((raw > 127).sum()), total=raw.size)


def sat(raw):
    return np.clip(raw, -128, 127).astype(np.int8)


def pool(x):
    extended = np.pad(x, ((0, 0), (2, 2), (2, 2)), constant_values=-128)
    windows = np.lib.stride_tricks.sliding_window_view(extended, (5, 5), axis=(1, 2))
    return windows.max(axis=(-2, -1))


def conv(x, p):
    w, b, m, sh = p['w_q'], p['b_q'], p['m'], p['sh']
    assert x.shape[0] == w.shape[1] and w.shape[2:] == (p['k'], p['k'])
    # This bounds every partial sum, in any MAC order, before narrowing.
    bound = np.abs(b) + 128 * np.abs(w).sum(axis=(1, 2, 3))
    assert bound.max() < 2**31
    bound49 = bound * m + (1 << (sh - 1))
    assert bound49.max() < 2**48
    acc = jose.conv_int(x, w, b, p['k'], p['s'], p['zi'])
    raw = rounded(acc * m[:, None, None], sh[:, None, None])
    pre = sat(raw)
    y = p['lut'][pre.astype(np.int16) + 128].astype(np.int8)
    details = dict(acc_bound=int(bound.max()), acc_min=int(acc.min()), acc_max=int(acc.max()),
                   rounded_product_bound=int(bound49.max()), shift_min=int(sh.min()),
                   shift_max=int(sh.max()), pre_clips=counts(raw))
    return y, dict(acc=acc, rounded=raw, pre=pre), details


def merge(xs, zeros, m, sh, zo):
    # All terms have the same denominator. Round only once for a residual.
    assert len(xs) == len(zeros) == len(m) and 1 <= sh <= 40
    assert all(x.shape == xs[0].shape for x in xs) and all(0 < v < 65536 for v in m)
    bound = sum(max(128 + z, 127 - z) * v for z, v in zip(zeros, m))
    assert bound + (1 << (sh - 1)) < 2**31
    total = sum((x.astype(np.int64) - z) * v for x, z, v in zip(xs, zeros, m))
    raw = rounded(total, sh) + zo
    return sat(raw), dict(weighted=total, rounded=raw), dict(sum_bound=bound, clips=counts(raw))


def main():
    # Decimal scales are inert metadata. No real-valued arithmetic in this process.
    plan = json.loads((D / 'plan.json').read_text(), parse_float=str)
    for path, sha in [(D / 'L5.npy', plan['input_sha256'])] + [
            (PARAMS / file, sha) for file, sha in plan['parameters'].items()]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, path
    GOLD.mkdir(exist_ok=True)
    tensors, domains, stats = {}, {}, {}
    for node in plan['nodes']:
        name, kind, keys = node['name'], node['op'], node['inputs']
        xs = [tensors[k] for k in keys]
        zeros = [domains[k][1] for k in keys]
        domain = node['scale'], node['zero']
        assert name not in tensors and -128 <= domain[1] <= 127
        if kind in ('split', 'cat', 'pool'):
            assert all(domains[k] == domain for k in keys)
        extra, info = {}, {}
        if kind == 'input':
            y = np.load(D / 'L5.npy')
        elif kind == 'conv':
            p = load_params(node)
            assert p['zi'] == zeros[0]
            y, extra, info = conv(xs[0], p)
        elif kind in ('add', 'requant'):
            assert len(xs) == (2 if kind == 'add' else 1)
            y, extra, info = merge(xs, zeros, node['m'], node['shift'], node['zero'])
        elif kind == 'split':
            y = np.split(xs[0], 2, axis=0)[node['index']]
        elif kind == 'cat':
            y = np.concatenate(xs, axis=0)
        elif kind == 'pool':
            y = pool(xs[0])
        else:
            raise ValueError(kind)
        assert list(y.shape) == node['shape_chw'] and y.dtype == np.int8, name
        tensors[name], domains[name] = y, domain
        for label, value in extra.items():
            assert value.shape == y.shape and -2**31 <= value.min() <= value.max() < 2**31
            dtype = np.int8 if label == 'pre' else np.int32
            np.save(GOLD / f'{name}.{label}.npy', value.astype(dtype))
        np.save(GOLD / f'{name}.npy', y)
        stats[name] = dict(**info, min=int(y.min()), max=int(y.max()), size=y.size,
                           at_min=int((y == -128).sum()), at_max=int((y == 127).sum()))
    (D / 'integer_stats.json').write_text(json.dumps(stats, indent=2) + '\n')
    print(f'Integer replay complete. {len(tensors)} tensor nodes.')


if __name__ == '__main__':
    main()
