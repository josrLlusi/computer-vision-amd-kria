"""Check every integer boundary and both FP32 controls without running Detect."""
import json
import os
import tempfile

import build as b
from build import D, GOLD, PREFIX, PARAM, REF, load, np, torch
import verify as body_check
import validate as psa_check
from integer import counts


def unpack(path):
    lines = path.read_text().splitlines()
    assert len(lines)==2800 and all(len(line)==32 for line in lines)
    return np.frombuffer(b''.join(bytes.fromhex(line)[::-1] for line in lines),np.int8)


def check_packing(arrays, nodes):
    data = unpack(D/'act_init.hex')
    original = unpack(GOLD/'act_init.hex')
    scales = load(GOLD/'quantization.json')['stats']['s_in']
    for j,(key,shape) in enumerate(zip(b.OUTPUTS,[(64,20,20),(128,10,10),(256,5,5)])):
        start,stop = [0,1600,2400][j], [1600,2400,2800][j]
        n = nodes[key]
        assert n['base_word']==start and n['scale']==scales[j] and n['zero']==0
        assert arrays[key].shape==shape
        for buf,ref in [(data,arrays[key]),(original,np.load(GOLD/f'{key}_int8.npy'))]:
            flat = buf[16*start:16*stop]
            back = flat.reshape(shape[1],shape[2],shape[0]).transpose(2,0,1)
            np.testing.assert_array_equal(back,ref,strict=True)
    return dict(words=2800,bytes=int(data.size),mismatches=0,original_layout_exact=True)


@torch.no_grad()
def main():
    body_check.directed()
    model,domains,inputs = b.fixture()
    original = {k:np.load(REF/(k+'.npy')) for k in inputs}
    refs = dict(original=b.controls(model,original,original=True),
                same_input=b.controls(model,inputs))
    plan = load(D/'plan.json')
    nodes = {n['name']:n for n in plan['nodes']}
    for file,sha in plan['frozen'].items():
        assert b.sha(GOLD/file)==sha
    assert b.sha(PARAM/'exp.hex')==b.sha(b.ATT/'parameters/exp.hex')
    stats = load(D/'integer_stats.json')
    arrays,real,metrics,checked = {},{},{},set()
    clips = dict(pre={},lut={},requant={},add={},head_input={})

    def check(name,expected):
        actual = np.load(D/'golden'/(name+'.npy'))
        assert str(actual.dtype)==stats['tensors'][name]['dtype']
        np.testing.assert_array_equal(actual,expected,err_msg=name)
        checked.add(name)
        return actual

    for name,n in nodes.items():
        op,keys = n['op'],n['inputs']
        xs = [arrays[k] for k in keys]
        extra = {}
        if op=='input':
            y = np.load(b.INPUTS[name])
            assert domains[name]==(n['scale'],n['zero'])
        elif op=='up':
            i = np.arange(xs[0].shape[1]*2)//2
            y = xs[0][:,i[:,None],i[None,:]]
        elif op=='cat':
            y = np.vstack(xs)
        elif op=='split':
            start = n['index'] * n['shape'][0]
            y = xs[0][start:start+n['shape'][0]]
        elif op=='conv':
            spec = dict(n,name=str(PARAM/name),shape_chw=n['shape'])
            if n['groups']==1:
                y,extra,lut = body_check.check_conv(spec,xs[0],nodes[keys[0]],model)
            else:
                spec['module'] = spec['module'][1:]
                y,extra,lut = psa_check.check_conv(model,spec,nodes[keys[0]],xs[0])
            clips['lut'][name] = lut
            clips['pre'][name] = counts(extra['rounded'])
            assert clips['pre'][name]==stats['checks'][name]['pre_clips']
        elif op in ('add','requant'):
            total = np.zeros_like(xs[0],dtype=np.int64)
            for x,k,m in zip(xs,keys,n['m']):
                assert m==round(nodes[k]['scale']/n['scale']*(1<<n['shift']))
                total += x.astype(np.int64)*m - m*nodes[k]['zero']
            raw = body_check.nearest(total,n['shift']) + n['zero']
            y = raw.clip(-128,127)
            extra = dict(weighted=total,rounded=raw)
            clips[op][name] = counts(raw)
            assert clips[op][name]==stats['checks'][name]['clips']
        elif op=='spatial':
            if name==PREFIX+'heads':
                local = {k[len(PREFIX):]:v for k,v in nodes.items() if k.startswith(PREFIX)}
                spatial = psa_check.check_spatial(xs[0],local,plan['attention'])
                for k in spatial.keys()-local.keys():
                    check(PREFIX+k,spatial[k])
            y = spatial[name[len(PREFIX):]]
        elif op=='head_input':
            src = nodes[keys[0]]
            table = np.frombuffer(bytes.fromhex((PARAM/(name+'.hex')).read_text()),np.int8)
            codes = (np.arange(-128,128)-src['zero'])*src['scale']
            np.testing.assert_array_equal(table,np.rint(codes/n['scale']).clip(-128,127))
            raw = np.rint(real[keys[0]]/n['scale'])
            y = raw.clip(-128,127)
            clips['head_input'][name] = counts(raw)
        else:
            raise ValueError(op)
        for suffix,v in extra.items():
            check(name+'.'+suffix,v)
        a = arrays[name] = check(name,y)
        assert list(a.shape)==n['shape']
        real[name] = (a.astype(np.float64)-n['zero'])*n['scale']
        metrics[name] = {tag:body_check.score(real[name],fp[n['reference']]) for tag,fp in refs.items()}
        if op=='head_input':
            metrics[name]['conversion_only'] = body_check.score(real[name],real[keys[0]])
    assert checked=={p.stem for p in (D/'golden').glob('*.npy')}==set(stats['tensors'])
    # Also isolate local layer error using the dequantized native parent tensors.
    for i in range(11,23):
        sources = b.ROUTES.get(i,[i-1])
        xs = [torch.from_numpy(real[f'L{k}'].astype(np.float32))[None] for k in sources]
        control = model[i](xs if i in b.ROUTES else xs[0])[0].numpy()
        metrics[f'L{i}']['local_input'] = body_check.score(real[f'L{i}'],control)
    packing = check_packing(arrays,nodes)
    sums = {group:{k:sum(c[k] for c in by_node.values()) for k in ('low','high','total')}
            for group,by_node in clips.items()}
    checks = stats['checks']
    convs = [v for v in checks.values() if 'acc_min' in v]
    bounds = dict(peak_mac=max(max(abs(v['acc_min']),abs(v['acc_max'])) for v in convs),
                  partial_sum_bound=max(v['acc_bound'] for v in convs),
                  product_bound=max(v['rounded_product_bound'] for v in convs),
                  join_bound=max(v.get('sum_bound',0) for v in checks.values()),
                  shift_min=min(v['shift_min'] for v in convs),shift_max=max(v['shift_max'] for v in convs))
    report = dict(checked_arrays=len(checked),mismatches=0,official_graph_checks='exact',
                  packing=packing,bounds=bounds,saturation=sums,clips=clips,
                  attention=checks[PREFIX+'heads'],metrics=metrics)
    (D/'comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('PASS',len(checked),packing,bounds,sums)
    for key in [f'L{i}' for i in range(11,23)]+list(b.OUTPUTS):
        print(key,nodes[key]['shape'],*(f"{v['relative_l2']:.5%}" for v in metrics[key].values()))
    for group,rows in clips.items():
        print(group,[(k,v['low'],v['high']) for k,v in rows.items() if v['low']+v['high']>0])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(YOLO_CONFIG_DIR=tmp,MPLCONFIGDIR=tmp)
        main()
