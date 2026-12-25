"""Read the actual Phase 2A RAM images. No checkpoint reconstruction or calibration."""
from pathlib import Path
import sys

import numpy as np

D = Path(__file__).resolve().parent
B = D.parent
ROOT = B.parent
GOLD = ROOT/'phase_2a/golden/160'
NECK = B/'integer_neck'
sys.path.insert(0, str(ROOT/'py'))
import golden as g

PORTS = ('P3', 'P4', 'P5')


def load_head():
    def words(name):
        return [int(line, 16) for line in (GOLD/(name+'.hex')).read_text().splitlines()]

    prog, par = words('prog'), words('par')
    lut = [(v+128) % 256 - 128 for v in words('lut')]
    sig = np.array(words('sig'), dtype=np.int64)
    w = np.frombuffer(bytes.fromhex((GOLD/'wgt.hex').read_text()), np.int8).reshape(-1,16)[:,::-1]
    layers = []
    assert prog[:4] == [24,80,5,16]
    for i in range(g.HDR_WORDS, len(prog), g.LAYER_WORDS):
        _, _, wb, pb, lb, hw, channels, flags = prog[i:i+8]
        cin, cout = (channels >> 16)*16, channels & 65535
        k, dw, act = flags >> 3, bool(flags & 1), bool(flags & 2)
        if dw:
            weight = w[wb:wb+cin//16*k*k].reshape(-1,k,k,16).transpose(0,3,1,2).reshape(cin,k,k)
        else:
            weight = w[wb:wb+cout*k*k*cin//16].reshape(cout,k,k,cin).transpose(0,3,1,2)
        params = np.array(par[pb:pb+cout], dtype=np.int64)
        bias = (params & 0xffffffff).astype(np.int32)
        layers.append(g.LayerQ(cin,cout,k,hw>>16,hw & 65535,weight,bias,
                               (params>>32) & 65535,params>>48,dw,act,bool(flags & 4),
                               lut[lb:lb+256] if act else None))
    empty = [np.zeros((64<<i,20>>i,20>>i),dtype=np.int8) for i in range(3)]
    p = g.assemble(empty,[layers[i:i+3] for i in (0,8,16)],
                   [layers[i+3:i+8] for i in (0,8,16)],80,5,[3,4,5],sig,L=16)
    assert p.prog == prog and p.par == par and p.lut == lut and np.array_equal(p.wgt,w)
    return p


def run_head(p, data, stats, tables=None):
    p.act_init = g.set_inputs(p, [data[k] for k in PORTS])
    act = p.act_init.copy()
    box = np.zeros(p.box_words,dtype=np.int64)
    for i, layer in enumerate(p.layers):
        x = g.read_tensor(act,layer.in_base,layer.cin,layer.H,layer.W,p.L)
        acc = g.np_conv_acc(x,layer)
        bound = 128*np.abs(layer.w).reshape(layer.cout,-1).sum(1)
        biased = bound + np.abs(layer.bias)
        product = biased*layer.mult + (1 << (layer.shift-1))
        assert bound.max() < 2**31 and biased.max() < 2**33 and product.max() < 2**50
        assert (np.abs(acc) <= bound[:,None,None]).all()
        t = (acc + layer.bias[:,None,None])*layer.mult[:,None,None]
        shift = layer.shift[:,None,None]
        raw = (t + (1 << (shift-1))) >> shift
        limit = 32768 if layer.sat16 else 128
        label = 'box' if layer.sat16 else 'pre' if layer.act else 'class'
        stats[f'head.{i}'] = dict(acc_min=int(acc.min()),acc_max=int(acc.max()),
            acc_bound=int(bound.max()),bias_sum_bound=int(biased.max()),
            rounded_product_bound=int(product.max()),
            **{label+'_clips':dict(low=int((raw < -limit).sum()),high=int((raw >= limit).sum()),total=raw.size)})
        if layer.act and tables is not None:
            codes = tables[f"head.{i}"][raw.clip(-128,127)+128]
            stats[f"head.{i}"]["lut_clips"] = dict(low=int((codes < -128).sum()),high=int((codes > 127).sum()),total=codes.size)
        y = g.np_requant(acc,layer)
        if layer.sat16:
            box[layer.out_base:layer.out_base+y.size] = y.reshape(4,-1).T.reshape(-1)
        else:
            g.write_tensor(act,layer.out_base,y,p.L)
    rows = np.asarray(g.post(act,box,p,100),dtype=np.int64)
    return act,box,rows


def vectors(p,act,box,rows):
    for a,b in zip((act,box),g.golden_layers(p)):
        np.testing.assert_array_equal(a,b)
    g.write_files(p,D/'head',rows,act,box)
    for file in ('prog.hex','wgt.hex','par.hex','lut.hex','sig.hex','act_init.hex'):
        reference = NECK if file=='act_init.hex' else GOLD
        assert (D/'head'/file).read_bytes() == (reference/file).read_bytes(), file


if __name__=='__main__':
    program = load_head()
    inputs = {k:np.load(NECK/'golden'/f'{k}.npy') for k in PORTS}
    vectors(program,*run_head(program,inputs,{}))
