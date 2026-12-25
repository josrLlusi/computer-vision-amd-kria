"""Check serialized arithmetic and compare L10 to two official PyTorch forwards."""
import json
import os
import tempfile

import numpy as np
import torch

import calibrate as cal
import replay
from attention import softmax
from verify import directed, nearest, score  # Phase 3B.4A

D = cal.D


def check_conv(layer, spec, src, x):
    p = replay.parameters(spec)
    m = layer.get_submodule(spec['module'])
    f = torch.nn.utils.fusion.fuse_conv_bn_eval(m.conv,m.bn)
    w, b = f.weight.detach().double().numpy(), f.bias.detach().double().numpy()
    sw = np.maximum(np.abs(w).max((1,2,3)),1e-12)/127
    np.testing.assert_array_equal(sw,spec['weight_scales'])
    np.testing.assert_array_equal(p['w_q'],np.rint(w/sw[:,None,None,None]).clip(-127,127))
    unit = src['scale'] * sw
    ratio = unit / spec['pre_scale']
    bias = np.rint(b/unit + spec['pre_zero']/ratio).astype(np.int64)
    np.testing.assert_array_equal(p['b_q'],bias-src['zero']*p['w_q'].sum((1,2,3)))
    np.testing.assert_array_equal(p['m'],np.rint(ratio * (2**p['sh'])))
    centered = x.astype(np.int64)-src['zero']
    if spec['groups'] == 1:
        acc = np.einsum('oc,chw->ohw',p['w_q'][:,:,0,0],centered)
    else:
        assert spec['groups'] == len(centered)
        windows = np.lib.stride_tricks.sliding_window_view(
            np.pad(centered,((0,0),(1,1),(1,1))), (3,3), axis=(1,2))
        acc = np.einsum('cij,chwij->chw',p['w_q'][:,0],windows)
    acc += bias[:,None,None]
    raw = nearest(acc*p['m'][:,None,None],p['sh'][:,None,None])
    pre = raw.clip(-128,127)
    u = (np.arange(-128,128)-spec['pre_zero'])*spec['pre_scale']
    if spec['activation']=='SiLU':
        u = cal.jose.silu(u)
    unclipped = np.rint(u/spec['scale']).astype(np.int64)+spec['zero']
    np.testing.assert_array_equal(p['lut'],unclipped.clip(-128,127))
    return (p['lut'][pre+128], dict(acc=acc,rounded=raw,pre=pre),
            replay.base.counts(unclipped[pre+128]))


def check_spatial(qkv, specs, cfg):
    # Cross-check the 160 fixture independently in position-major order.
    n = specs['qkv']
    assert qkv.shape == (256,5,5)
    out = {}
    flat = qkv.transpose(1,2,0).reshape(25,2,128)
    out['heads'] = flat.transpose(1,2,0)
    q,k,v = flat[:,:,:32],flat[:,:,32:64],flat[:,:,64:]
    out.update(q=q.transpose(1,2,0),k=k.transpose(1,2,0),v=v.transpose(1,2,0))
    out['v_map'] = v.reshape(5,5,128).transpose(2,0,1)
    z = n['zero']
    q,k,v = (a.astype(np.int64)-z for a in (q,k,v))
    dot = np.einsum('ihd,jhd->hij',q,k)
    out['qk'] = dot
    f = cfg['score_factor']
    assert f['m'][0] == round(n['scale']**2 * 32**-0.5 * 256 * (1<<f['shift']))
    out['scores_raw'] = nearest(dot*f['m'][0],f['shift'])
    scores = out['scores'] = out['scores_raw'].clip(-32768,32767)
    out['row_max'] = scores.max(-1,keepdims=True)
    out['distance'] = out['row_max']-scores
    out['index'] = np.minimum(out['distance'],3072)
    lut = np.rint(np.exp(-np.arange(3073)/256)*32768).astype(np.int64)
    np.testing.assert_array_equal(lut,np.frombuffer(bytes.fromhex((cal.PARAM/'exp.hex').read_text()),'>u2'))
    weights = out['exp'] = lut[out['index']]
    total = out['denom'] = weights.sum(-1,keepdims=True)
    # Independent full-prefix division instead of the replay's running remainder.
    prefix = weights.cumsum(-1)*32768 + total//2
    out['remainder'] = prefix % total
    probs = out['prob'] = np.diff(prefix//total,axis=-1,prepend=0)
    assert probs.shape == (2,25,25) and np.all(probs.sum(-1)==32768)
    av = out['av_heads'] = np.einsum('hij,jhd->hdi',probs,v)
    f = cfg['av_factor']
    assert f['m'][0] == round(n['scale']/specs['av']['scale']*(1<<(f['shift']-15)))
    out['av_raw'] = nearest(av*f['m'][0],f['shift']).reshape(128,5,5)+specs['av']['zero']
    out['av'] = out['av_raw'].clip(-128,127)
    # Exercise uniform rows, signed extrema, a single dominant key and score offsets.
    rows = np.full((1,3,25),-32768,dtype=np.int16)
    rows[0,1,7] = 32767
    rows[0,2] = np.arange(25)*16
    p = softmax(rows,lut,15)['prob']
    assert int(p[0,0].max())-int(p[0,0].min()) == 1
    assert p[0,1,7] == 32768 and np.count_nonzero(p[0,1]) == 1
    np.testing.assert_array_equal(p[:,2:],softmax(rows[:,2:]+1234,lut,15)['prob'])
    return out


def main():
    directed()
    layer, _, fixture = cal.model_and_inputs()
    refs = {'original_L9':cal.reference(layer,np.load(cal.prev.REF/'L9.npy')),
            'dequantized_L9':cal.reference(layer,fixture)}
    np.testing.assert_array_equal(refs['original_L9']['L10'],np.load(cal.prev.REF/'L10.npy'),strict=True)
    plan = json.loads((D/'plan.json').read_text())
    specs = {n['name']:n for n in plan['nodes']}
    saved = json.loads((D/'integer_stats.json').read_text())
    assert plan['checkpoint_sha256'] == cal.prev.sha(cal.prev.MODEL)
    details, checked, arrays, metrics = {}, set(), {}, {}

    def check(name, value):
        actual = np.load(replay.GOLD/(name+'.npy'))
        assert str(actual.dtype) == saved['tensors'][name]['dtype']
        np.testing.assert_array_equal(actual,value,err_msg=name)
        checked.add(name)
        return actual

    for key,n in specs.items():
        op, inputs = n['op'], n['inputs']
        xs = [arrays[i] for i in inputs]
        if op == 'input':
            y = np.load(cal.PREV/'golden/L9.npy')
        elif op == 'conv':
            y, taps, details[key] = check_conv(layer,n,specs[inputs[0]],xs[0])
            for suffix,tap in taps.items():
                check(key+'.'+suffix,tap)
        elif op == 'split':
            start = 128 if key=='branch' else 0
            y = xs[0][start:start+128]
        elif key == 'heads':
            spatial = check_spatial(xs[0],specs,plan['attention'])
            for tap in spatial.keys()-specs.keys():
                check(tap,spatial[tap])
            y = spatial[key]
        elif op in ('add','requant'):
            total = np.zeros(xs[0].shape,dtype=np.int64)
            for src,m,a in zip(inputs,n['m'],xs):
                assert m == round(specs[src]['scale']/n['scale']*(1<<n['shift']))
                total += a.astype(np.int64)*m-specs[src]['zero']*m
            raw = nearest(total,n['shift'])+n['zero']
            check(key+'.weighted',total)
            check(key+'.rounded',raw)
            y = raw.clip(-128,127)
        elif op == 'cat':
            y = np.vstack(xs)
        else:
            y = spatial[key]
        arrays[key] = check(key,y)
        assert list(y.shape) == n['shape']
        deq = (arrays[key].astype(np.float64)-n['zero'])*n['scale']
        metrics[key] = {tag:score(deq,fp[key]) for tag,fp in refs.items()}
    assert checked == {p.stem for p in replay.GOLD.glob('*.npy')} == set(saved['tensors'])
    probability = arrays['prob'].astype(np.float64)/32768
    ideal = torch.from_numpy(arrays['scores'].astype(np.float64)/256).softmax(-1).numpy()
    sm = dict(sum_min=int(arrays['prob'].sum(-1).min()),sum_max=int(arrays['prob'].sum(-1).max()),
              isolated_error=score(probability,ideal),heads={})
    for h in range(2):
        sm['heads'][h] = {tag:score(probability[h],fp['prob'][h]) for tag,fp in refs.items()}
    result = dict(checked_arrays=len(checked),mismatches=0,fp32_module_checks='exact',
                  directed_checks='pass',lut_clips=details,softmax=sm,metrics=metrics)
    (D/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('PASS',len(checked),'golden arrays. Relative L2 vs original and dequantized L9:')
    for key,row in metrics.items():
        print(key,*(f"{v['relative_l2']:.5%}" for v in row.values()))
    print('Softmax isolated:',sm['isolated_error'])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(YOLO_CONFIG_DIR=tmp,MPLCONFIGDIR=tmp)
        main()
