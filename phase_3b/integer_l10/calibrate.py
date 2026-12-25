"""Export L10 only. The replay runs separately without PyTorch or floating point."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

D = Path(__file__).resolve().parent
PREV = D.parent / 'integer_l6_l9'
sys.path.insert(0, str(PREV))
import export as prev
import numpy as np
import torch

jose = prev.jose
PARAM = D / 'parameters'
SCORE_BITS, PROB_BITS = 8, 15
EXP_LIMIT = 12 << SCORE_BITS


def model_and_inputs():
    from ultralytics import YOLO
    torch.set_num_threads(2)
    torch.manual_seed(0)
    for folder in (PREV, prev.REF):
        for line in (folder/'SHA256SUMS').read_text().splitlines():
            sha, name = line.split()
            assert prev.sha(folder/name) == sha, name
    saved = json.loads((PREV/'plan.json').read_text())
    assert prev.sha(prev.MODEL) == saved['checkpoint_sha256']
    assert prev.sha(Path(jose.__file__)) == saved['exporter_sha256']
    layer = YOLO(str(prev.MODEL)).model.eval().model[10]
    assert layer.f == -1 and type(layer).__name__ == 'C2PSA'
    assert layer.c == 128 and len(layer.m) == 1 and layer.m[0].add
    attn = layer.m[0].attn
    assert (attn.num_heads, attn.key_dim, attn.head_dim) == (2, 32, 64)
    assert attn.scale == 32**-0.5
    spec = saved['nodes'][-1]
    assert spec['name'] == 'L9'
    q = np.load(PREV/'golden/L9.npy')
    assert q.dtype == np.int8 and q.shape == (256,5,5)
    real = (q.astype(np.float64) - spec['zero']) * spec['scale']
    return layer, spec, real.astype(np.float32)


@torch.no_grad()
def reference(layer, x):
    """Expand the official operations and compare against actual module forwards."""
    t = {'L9': torch.from_numpy(x)[None]}
    block = layer.m[0]
    a = block.attn
    t['cv1'] = layer.cv1(t['L9'])
    t['skip'], t['branch'] = t['cv1'].split((layer.c, layer.c), 1)
    t['qkv'] = a.qkv(t['branch'])
    b, c, h, w = t['branch'].shape
    t['heads'] = t['qkv'].view(b, a.num_heads, 2*a.key_dim+a.head_dim, h*w)
    t['q'], t['k'], t['v'] = t['heads'].split([a.key_dim, a.key_dim, a.head_dim], 2)
    t['qk'] = t['q'].transpose(-2, -1) @ t['k']
    t['scores'] = t['qk'] * a.scale
    t['row_max'] = t['scores'].amax(-1, keepdim=True)
    t['distance'] = t['row_max'] - t['scores']
    t['exp'] = torch.exp(-t['distance'])
    t['denom'] = t['exp'].sum(-1, keepdim=True)
    t['prob'] = t['scores'].softmax(-1)
    t['av_heads'] = t['v'] @ t['prob'].transpose(-2, -1)
    t['av'] = t['av_heads'].view(b, c, h, w)
    t['v_map'] = t['v'].reshape(b, c, h, w)
    t['pe'] = a.pe(t['v_map'])
    t['positioned'] = t['av'] + t['pe']
    t['proj'] = a.proj(t['positioned'])
    t['res1'] = t['branch'] + t['proj']
    t['ffn1'] = block.ffn[0](t['res1'])
    t['ffn2'] = block.ffn[1](t['ffn1'])
    t['res2'] = t['res1'] + t['ffn2']
    t['skip_aligned'], t['res_aligned'] = t['skip'], t['res2']
    t['concat'] = torch.cat((t['skip'], t['res2']), 1)
    t['L10'] = layer.cv2(t['concat'])
    for key, official in [('proj', a(t['branch'])), ('res2', block(t['branch'])), ('L10', layer(t['L9']))]:
        torch.testing.assert_close(t[key], official, rtol=0, atol=0)
    return {name: a[0].numpy() for name,a in t.items()}


def projection(module, key, x, scale, zero):
    fused = torch.nn.utils.fusion.fuse_conv_bn_eval(module.conv, module.bn)
    w = fused.weight.detach().double().numpy()
    b = fused.bias.detach().double().numpy()
    k = w.shape[2]
    assert fused.stride == (1,1) and fused.dilation == (1,1) and fused.padding == (k//2,k//2)
    assert k == (3 if key == 'pe' else 1)
    assert fused.groups == (x.shape[0] if key == 'pe' else 1)
    silu = isinstance(module.act, torch.nn.SiLU)
    assert silu == (key in ('cv1','ffn1','L10'))
    assert silu or isinstance(module.act, torch.nn.Identity)
    # A diagonal calibration kernel lets Jose compute one common depthwise domain.
    # Only the 128 actual filters are exported and executed.
    kernel = w
    if key == 'pe':
        channels = np.arange(len(w))
        kernel = np.zeros((len(w),len(w),k,k))
        kernel[channels,channels] = w[:,0]
    x = x.astype(np.float64)
    kwargs = {}
    if not silu:
        so, zo = jose.out_range(jose.conv_float(x,kernel,b,k,1))
        kwargs.update(s_out=so, zo=zo)
    p = jose.calib(x,kernel,b,k,1,scale,use_silu=silu,zi=zero,**kwargs)
    if key == 'pe':
        p['w_q'] = p['w_q'][channels,channels][:,None]
    sw = np.maximum(np.abs(w).max((1,2,3)),1e-12)/127
    assert np.abs(p['b_q']).max() < 2**31 and np.abs(p['w_q']).max() <= 127
    assert 1 <= p['sh'].min() <= p['sh'].max() <= 40
    assert 1 <= p['m'].min() <= p['m'].max() <= 65535
    assert np.all(np.abs(scale*sw/p['s_mid'] * (2**p['sh']) - p['m']) <= 0.5)
    jose.write_params(p, str(PARAM/key)+'.', quiet=True)
    desc = dict(kernel=k, stride=1, groups=fused.groups, weights_oihw=list(w.shape),
                weight_scales=sw.tolist(), pre_scale=p['s_mid'], pre_zero=p['zp'],
                activation='SiLU' if silu else 'linear')
    return (p['s_out'],p['zo']), desc


def main():
    layer, src, x = model_and_inputs()
    fp = reference(layer,x)
    jose.pakai_kalibrasi(None)
    jose.AMAX_PCT, jose.PRE_LO, jose.ASYM_OUT = 99.99, -4.0, True
    PARAM.mkdir(exist_ok=True)
    shutil.copyfile(PREV/'golden/L9.npy', D/'L9.npy')
    nodes, domains = [], {}

    def emit(name, op, inputs, domain, **extra):
        scale, zero = domain
        assert scale > 0 and -128 <= zero <= 127
        domains[name] = domain
        nodes.append(dict(name=name,op=op,inputs=inputs,shape=list(fp[name].shape),
                          scale=scale,zero=zero,**extra))

    def conv(name, src, path):
        domain, desc = projection(layer.get_submodule(path), name, fp[src], *domains[src])
        emit(name, 'conv', [src], domain, module=path, **desc)

    def join(name, inputs, target=None):
        domain = target or jose.out_range(fp[name].astype(np.float64))
        factors = prev.factors([domains[k][0] for k in inputs], domain[0])
        emit(name, 'add' if len(inputs)==2 else 'requant', inputs, domain, **factors)

    emit('L9','input',[],(src['scale'],src['zero']))
    conv('cv1','L9','cv1')
    for i,key in enumerate(('skip','branch')):
        emit(key, 'split', ['cv1'], domains['cv1'], index=i)
    conv('qkv','branch','m.0.attn.qkv')
    att = layer.m[0].attn
    sq, zq = domains['qkv']
    score_scale = 2.0**-SCORE_BITS
    prob_scale = 2.0**-PROB_BITS
    av_domain = jose.out_range(fp['av'].astype(np.float64))
    score_mul = prev.factors([sq*sq*att.scale], score_scale)
    av_mul = prev.factors([sq], av_domain[0])
    av_mul['shift'] += PROB_BITS
    cfg = dict(heads=att.num_heads, key_dim=att.key_dim, value_dim=att.head_dim,
               score_bits_fraction=SCORE_BITS, probability_bits_fraction=PROB_BITS,
               exp_limit=EXP_LIMIT, score_factor=score_mul, av_factor=av_mul)
    lut = np.rint(np.exp(-np.arange(EXP_LIMIT+1)*score_scale)/prob_scale).astype(np.int64)
    jose.write_hex(lut, PARAM/'exp.hex', 4, quiet=True)
    emit('heads','reshape',['qkv'],(sq,zq))
    for key in ('q','k','v'):
        emit(key,'slice',['heads'],(sq,zq))
    emit('qk','dot',['q','k'],(sq*sq,0))
    emit('scores','scaled_dot',['qk'],(score_scale,0))
    emit('row_max','max',['scores'],(score_scale,0))
    emit('distance','subtract',['row_max','scores'],(score_scale,0))
    emit('exp','lookup',['distance'],(prob_scale,0))
    emit('denom','sum',['exp'],(prob_scale,0))
    emit('prob','normalize',['exp','denom'],(prob_scale,0))
    emit('av_heads','matmul',['v','prob'],(sq*prob_scale,0))
    emit('av','reshape_requant',['av_heads'],av_domain)
    emit('v_map','reshape',['v'],(sq,zq))
    conv('pe','v_map','m.0.attn.pe')
    join('positioned',['av','pe'])
    conv('proj','positioned','m.0.attn.proj')
    join('res1',['branch','proj'])
    conv('ffn1','res1','m.0.ffn.0')
    conv('ffn2','ffn1','m.0.ffn.1')
    join('res2',['res1','ffn2'])
    cat = jose.out_range(fp['skip'].astype(np.float64),fp['res2'].astype(np.float64))
    join('skip_aligned',['skip'],cat)
    join('res_aligned',['res2'],cat)
    emit('concat','cat',['skip_aligned','res_aligned'],cat)
    conv('L10','concat','cv2')
    assert sum(np.prod(n['weights_oihw']) for n in nodes if n['op']=='conv') == 246912
    plan = dict(version=1,checkpoint_sha256=prev.sha(prev.MODEL),input_sha256=prev.sha(D/'L9.npy'),
                calibration='dequantized integer L9, P99.99, PRE_LO=-4 for SiLU',
                attention=cfg, nodes=nodes,
                parameters={p.name:prev.sha(p) for p in sorted(PARAM.glob('*.hex'))})
    (D/'plan.json').write_text(json.dumps(plan,indent=2,allow_nan=False)+'\n')
    print(len(nodes),'nodes,',len(plan['parameters']),'HEX files',cfg)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(YOLO_CONFIG_DIR=tmp,MPLCONFIGDIR=tmp)
        main()
