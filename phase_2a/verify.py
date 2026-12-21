"""Baca ulang HEX yang akan dimuat RTL, hitung ulang ACT, BOX dan Top-K di CPU."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'py'))
import golden as g


def check(d):
    meta = json.loads((d/'meta.json').read_text())
    p = SimpleNamespace(**meta)
    assert p.L == 16 and p.n_layers == 24

    def words(file, n, bits):
        lines = (d/(file+'.hex')).read_text().splitlines()
        assert len(lines) == n and all(len(line) == bits//4 for line in lines), file
        if bits == 128:
            return np.frombuffer(bytes.fromhex(''.join(lines)), dtype=np.int8).reshape(n, 16)[:, ::-1]
        return np.array([int(x, 16) for x in lines], dtype=np.uint64)

    prog = words('prog', p.n_prog, 32).tolist()
    assert prog[:4] == [p.n_layers, p.nc, p.FB, p.L]
    assert prog[4:22] == sum(p.scales, [])
    w = words('wgt', p.n_wgt, 128)
    par = words('par', p.n_par, 64)
    lut = words('lut', p.n_lut, 32).astype(np.int8)
    p.sig = words('sig', 256, 32)
    p.act_init = np.zeros((p.act_words, p.L), dtype=np.int64)
    p.act_init[:p.n_input_words] = words('act_init', p.n_input_words, 128)
    for i, base in enumerate(p.in_base):
        data = np.load(d/f'P{i+3}_int8.npy')
        np.testing.assert_array_equal(g.read_tensor(p.act_init, base, *data.shape, p.L), data)
    p.layers = []
    for j in range(32, len(prog), 8):
        src, dst, wi, pi, li, hw, channels, flags = prog[j:j+8]
        cin, cout = (channels >> 16)*16, channels & 65535
        k, dw, act = flags >> 3, bool(flags & 1), bool(flags & 2)
        if dw:
            weight = w[wi:wi+cin//16*k*k].reshape(-1,k,k,16).transpose(0,3,1,2).reshape(cin,k,k)
        else:
            weight = w[wi:wi+cin//16*k*k*cout].reshape(cout,k,k,cin).transpose(0,3,1,2)
        param = par[pi:pi+cout]
        layer = g.LayerQ(cin, cout, k, hw >> 16, hw & 65535, weight, param.astype(np.int32),
                         (param >> 32) & 65535, param >> 48, dw, act, bool(flags & 4),
                         lut[li:li+256] if act else None)
        layer.in_base, layer.out_base = src, dst
        p.layers.append(layer)
    a,b = g.golden_layers(p)
    np.testing.assert_array_equal(a, words('act_golden', p.act_words, 128))
    np.testing.assert_array_equal(b, words('box_golden', p.box_words, 16).astype(np.int16))
    np.testing.assert_array_equal(g.post(a,b,p,p.maxdet), np.loadtxt(d/'rows_golden.txt', dtype=int))
    print(d.name, 'PASS', p.act_words, p.box_words, p.n_rows)


if __name__ == '__main__':
    base = Path(sys.argv[1])
    for line in (base/'SHA256SUMS').read_text().splitlines():
        sha, file = line.split('  ', 1)
        assert hashlib.sha256((base/file).read_bytes()).hexdigest() == sha, file
    for size in ('160','320','640'):
        check(base/size)
