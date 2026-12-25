"""Replay only L11–L22 and pack Head inputs. All decimal metadata is inert."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

D = Path(__file__).resolve().parent
PARAM = D/'parameters'
GOLDEN = D/'golden'
PREFIX = 'L22.psa.'
sys.path[:0] = [str(D.parent/'integer_l10'), str(D.parents[1]/'py')]
from replay import base, depthwise, spatial
from golden import pack_word, write_hex, write_tensor


def pack(data, plan):
    lanes = plan['lanes']
    act = np.zeros((plan['input_words'],lanes),dtype=np.int8)
    cursor = 0
    for n in plan['nodes']:
        if n['op']=='head_input':
            a = data[n['name']]
            assert n['zero']==0 and n['base_word']==cursor and a.shape[0]%lanes==0
            write_tensor(act,cursor,a,lanes)
            cursor += a.size//lanes
    assert cursor==len(act)==2800 and lanes==16
    write_hex(D/'act_init.hex',(pack_word(word) for word in act),8*lanes)


def main():
    plan = json.loads((D/'plan.json').read_text(),parse_float=str)
    for filename,checksum in plan['parameters'].items():
        assert hashlib.sha256((PARAM/filename).read_bytes()).hexdigest()==checksum,filename
    nodes = {n['name']:n for n in plan['nodes']}
    assert len(nodes)==len(plan['nodes'])
    data,stats = {},{}
    for name,n in nodes.items():
        keys,op = n['inputs'],n['op']
        xs = [data[k] for k in keys]
        zeros = [nodes[k]['zero'] for k in keys]
        if op in ('up','split','cat'):
            assert all((nodes[k]['scale'],nodes[k]['zero'])==(n['scale'],n['zero']) for k in keys)
        taps,info = {},{}
        if op=='input':
            path = D/'inputs'/(name+'.npy')
            assert hashlib.sha256(path.read_bytes()).hexdigest()==n['sha256']
            y = np.load(path)
        elif op=='up':
            y = np.repeat(np.repeat(xs[0],2,axis=1),2,axis=2)
        elif op=='cat':
            y = np.concatenate(xs,axis=0)
        elif op=='split':
            y = np.split(xs[0],2,axis=0)[n['index']]
        elif op=='conv':
            p = base.load_params(dict(n,name=str(PARAM/name)))
            assert p['zi']==zeros[0] and xs[0].dtype==np.int8
            kernel = base.conv if n['groups']==1 else depthwise
            y,taps,info = kernel(xs[0],p)
        elif op in ('add','requant'):
            assert len(xs)==(2 if op=='add' else 1)
            y,taps,info = base.merge(xs,zeros,n['m'],n['shift'],n['zero'])
        elif op=='spatial':
            if name==PREFIX+'heads':
                lut = np.frombuffer(bytes.fromhex((PARAM/'exp.hex').read_text()),'>u2').astype(np.int64)
                values,info = spatial(xs[0],zeros[0],nodes[PREFIX+'av']['zero'],plan['attention'],lut)
                data.update({PREFIX+k:v for k,v in values.items()})
            y = data[name]
        elif op=='head_input':
            table = np.frombuffer(bytes.fromhex((PARAM/(name+'.hex')).read_text()),np.int8)
            assert len(table)==256
            y = table[xs[0].astype(np.int16)+128]
        else:
            raise ValueError(op)
        assert list(y.shape)==n['shape'] and y.dtype.kind in 'iu', name
        assert op=='spatial' or y.dtype==np.int8
        data[name] = y
        for label,t in taps.items():
            assert t.shape==y.shape and -2**31<=t.min()<=t.max()<2**31
            data[name+'.'+label] = t.astype(np.int8 if label=='pre' else np.int32)
        if info:
            stats[name] = info
    GOLDEN.mkdir(exist_ok=True)
    tensors = {}
    for name,a in data.items():
        assert a.dtype.kind in 'iu'
        np.save(GOLDEN/(name+'.npy'),a)
        tensors[name] = dict(shape=list(a.shape),dtype=str(a.dtype),minimum=int(a.min()),
                             maximum=int(a.max()),size=a.size)
    pack(data,plan)
    (D/'integer_stats.json').write_text(json.dumps(dict(checks=stats,tensors=tensors),indent=2)+'\n')
    print(len(data),'integer arrays;',plan['input_words'],'packed input words')
    print(stats[PREFIX+'heads'])


if __name__=='__main__':
    main()
