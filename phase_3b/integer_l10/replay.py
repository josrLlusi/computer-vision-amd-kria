"""L10 integer inference. All floating-point metadata is parsed as inert strings."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent / 'integer_l6_l9'))
import integer as base
from attention import spatial

PARAM = D / 'parameters'
GOLD = D / 'golden'


def parameters(node):
    # Resolve the filename stem absolutely so the shared loader reads only L10 files.
    return base.load_params(dict(node, name=str(PARAM / node['name'])))


def depthwise(x, p):
    """Apply the verified convolution once per input channel. No cross-channel MACs."""
    assert p['w_q'].shape == (len(x), 1, 3, 3)
    outputs, parts, stats = [], [], []
    for c in range(len(x)):
        one = dict(p)
        for key in ('w_q', 'b_q', 'm', 'sh'):
            one[key] = p[key][c:c+1]
        out, taps, info = base.conv(x[c:c+1], one)
        outputs.append(out)
        parts.append(taps)
        stats.append(info)
    merged = {key: np.concatenate([item[key] for item in parts]) for key in parts[0]}
    summary = {key: (min if key.endswith('_min') else max)(r[key] for r in stats)
               for key in stats[0] if key != 'pre_clips'}
    summary['pre_clips'] = base.counts(merged['rounded'])
    return np.concatenate(outputs), merged, summary


def main():
    plan = json.loads((D/'plan.json').read_text(), parse_float=str)
    for file, sha in [(D/'L9.npy', plan['input_sha256'])] + [
            (PARAM/name, value) for name,value in plan['parameters'].items()]:
        assert hashlib.sha256(file.read_bytes()).hexdigest() == sha, file
    cfg = plan['attention']
    lut = np.frombuffer(bytes.fromhex((PARAM/'exp.hex').read_text()), dtype='>u2').astype(np.int64)
    assert len(lut) == cfg['exp_limit']+1
    nodes = {n['name']:n for n in plan['nodes']}
    data, checks = {}, {}
    for name, n in nodes.items():
        keys, op = n['inputs'], n['op']
        xs = [data[k] for k in keys]
        zeros = [nodes[k]['zero'] for k in keys]
        extra, stats = {}, {}
        if op == 'input':
            y = np.load(D/'L9.npy')
        elif op == 'conv':
            p = parameters(n)
            assert p['zi'] == zeros[0] and xs[0].dtype == np.int8
            fn = base.conv if n['groups']==1 else depthwise
            y, extra, stats = fn(xs[0],p)
        elif op == 'split':
            y = np.split(xs[0],2)[n['index']]
        elif name == 'heads':
            attention, checks['spatial'] = spatial(xs[0],zeros[0],nodes['av']['zero'],cfg,lut)
            data.update(attention)
            y = data[name]
        elif name in data:
            y = data[name]
        elif op in ('add','requant'):
            assert all(x.dtype == np.int8 for x in xs)
            y, extra, stats = base.merge(xs,zeros,n['m'],n['shift'],n['zero'])
        elif op == 'cat':
            assert all((nodes[k]['scale'],nodes[k]['zero']) == (n['scale'],n['zero']) for k in keys)
            y = np.concatenate(xs)
        else:
            raise ValueError(op)
        assert list(y.shape)==n['shape'] and y.dtype.kind in 'iu', name
        data[name] = y
        for k,v in extra.items():
            assert v.shape == y.shape and -2**31 <= v.min() <= v.max() < 2**31
            data[name+'.'+k] = v.astype(np.int8 if k=='pre' else np.int32)
        if stats:
            checks[name] = stats
    GOLD.mkdir(exist_ok=True)
    records = {}
    for name, a in data.items():
        assert a.dtype.kind in 'iu'
        np.save(GOLD/(name+'.npy'), a)
        records[name] = dict(shape=list(a.shape), dtype=str(a.dtype), minimum=int(a.min()),
                             maximum=int(a.max()), size=a.size)
    result = dict(checks=checks, tensors=records)
    (D/'integer_stats.json').write_text(json.dumps(result,indent=2)+'\n')
    print(len(records),'integer arrays', checks['spatial'])


if __name__ == '__main__':
    main()
