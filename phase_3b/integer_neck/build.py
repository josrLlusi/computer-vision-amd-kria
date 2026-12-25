"""Compile the official L11–L22 graph and freeze one-image calibration."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

D = Path(__file__).resolve().parent
B = D.parent
ROOT = B.parent
ATT = B / 'integer_l10'
BODY = B / 'integer_l6_l9'
GOLD = ROOT / 'phase_2a/golden/160'
REF = B / 'reference'
PARAM = D / 'parameters'
sys.path[:0] = [str(ATT), str(ROOT / 'py')]
import calibrate as cal
from calibrate import torch, np, prev, jose
import quantize

sha = prev.sha
INPUTS = {'L4': B/'backbone_int8/vectors/L4.npy',
          'L6': BODY/'golden/L6.npy', 'L10': ATT/'golden/L10.npy'}
OUTPUTS = {'P3':'L16', 'P4':'L19', 'P5':'L22'}
ROUTES = {12:[11,6], 15:[14,4], 18:[17,13], 21:[20,10]}
PREFIX = 'L22.psa.'


def load(path):
    return json.loads(path.read_text())


def fixture():
    from ultralytics import YOLO
    torch.set_num_threads(2)
    torch.manual_seed(0)
    for folder in (REF, B/'backbone_int8', BODY, ATT, GOLD.parent):
        for line in (folder/'SHA256SUMS').read_text().splitlines():
            checksum, name = line.split()
            assert sha(folder/name) == checksum, name
    assert sha(prev.MODEL) == load(GOLD.parent/'run.json')['checkpoint']
    assert sha(Path(jose.__file__)) == load(BODY/'plan.json')['exporter_sha256']
    l4 = load(B/'backbone_int8/metrics.json')['layers']['L4']
    domains = {'L4':(l4['scale'],l4['zero_point'])}
    for name, folder in [('L6',BODY), ('L10',ATT)]:
        spec, = [n for n in load(folder/'plan.json')['nodes'] if n['name']==name]
        domains[name] = spec['scale'], spec['zero']
    values = {}
    for name,path in INPUTS.items():
        q = np.load(path)
        assert q.dtype == np.int8 and q.shape == np.load(REF/(name+'.npy')).shape
        s,z = domains[name]
        values[name] = ((q.astype(np.float64)-z)*s).astype(np.float32)
    model = YOLO(str(prev.MODEL)).model.eval().model
    for i in (13,16,19):
        m = model[i].m
        assert len(m)==1 and type(m[0]).__name__=='C3k' and len(m[0].m)==2
        assert all(b.add for b in m[0].m)
    b, psa = model[22].m[0]
    assert b.add and psa.add and len(model[22].m)==1
    assert (psa.attn.num_heads,psa.attn.key_dim,psa.attn.head_dim)==(2,32,64)
    return model, domains, values


def graph():
    # Instantiate the verified Phase 3B.4A nested C3k graph with new paths and widths.
    template = [node for node in prev.graph() if node[0].split('.')[0]=='L6']
    for i in range(11,22):
        name, src = f'L{i}', f'L{i-1}'
        if i in (11,14):
            yield name,'up',[src],None
        elif i in ROUTES:
            yield name,'cat',[f'L{j}' for j in ROUTES[i]],None
        elif i in (17,20):
            yield name,'conv',[src],name
        else:
            def rename(k):
                return src if k=='L5' else k.replace('L6',name,1)
            for key,op,keys,arg in template:
                yield rename(key),op,[rename(k) for k in keys],rename(arg) if op=='conv' else arg
    yield 'L22.cv1','conv',['L21'],'L22.cv1'
    for j in (0,1):
        yield f'L22.split{j}','split',['L22.cv1'],j
    yield 'L22.bn.cv1','conv',['L22.split1'],'L22.m.0.0.cv1'
    yield 'L22.bn.cv2','conv',['L22.bn.cv1'],'L22.m.0.0.cv2'
    yield 'L22.bn.add','add',['L22.split1','L22.bn.cv2'],None
    p = PREFIX
    yield p+'qkv','conv',['L22.bn.add'],'L22.m.0.1.attn.qkv'
    yield p+'heads','spatial',[p+'qkv'],None
    yield p+'pe','conv',[p+'v_map'],'L22.m.0.1.attn.pe'
    yield p+'positioned','add',[p+'av',p+'pe'],None
    yield p+'proj','conv',[p+'positioned'],'L22.m.0.1.attn.proj'
    yield p+'res1','add',['L22.bn.add',p+'proj'],None
    yield p+'ffn1','conv',[p+'res1'],'L22.m.0.1.ffn.0'
    yield p+'ffn2','conv',[p+'ffn1'],'L22.m.0.1.ffn.1'
    yield p+'res2','add',[p+'res1',p+'ffn2'],None
    yield 'L22.cat','cat',['L22.split0','L22.split1',p+'res2'],None
    yield 'L22','conv',['L22.cat'],'L22.cv2'


def expand_attention(qkv, att):
    t = {}
    _,_,h,w = qkv.shape
    t['heads'] = qkv.view(1,att.num_heads,2*att.key_dim+att.head_dim,h*w)
    t['q'],t['k'],t['v'] = t['heads'].split([att.key_dim,att.key_dim,att.head_dim],2)
    t['qk'] = t['q'].transpose(-2,-1) @ t['k']
    t['scores'] = t['qk'] * att.scale
    t['row_max'] = t['scores'].amax(-1,keepdim=True)
    t['distance'] = t['row_max'] - t['scores']
    t['exp'] = torch.exp(-t['distance'])
    t['denom'] = t['exp'].sum(-1,keepdim=True)
    t['prob'] = t['scores'].softmax(-1)
    t['av_heads'] = t['v'] @ t['prob'].transpose(-2,-1)
    t['av'] = t['av_heads'].reshape(1,-1,h,w)
    t['v_map'] = t['v'].reshape(1,-1,h,w)
    return {PREFIX+k:v for k,v in t.items()}


@torch.no_grad()
def controls(model, inputs, original=False):
    t = {k:torch.from_numpy(v.copy())[None] for k,v in inputs.items()}
    official = t.copy()
    for i in range(11,23):
        layer = model[i]
        paths = layer.f if isinstance(layer.f,list) else [layer.f]
        parents = [i+j if j<0 else j for j in paths]
        assert parents == ROUTES.get(i,[i-1])
        args = [official[f'L{j}'] for j in parents]
        y = layer(args if isinstance(layer.f,list) else args[0])
        official[f'L{i}'] = y
        if original:
            np.testing.assert_array_equal(y[0].numpy(),np.load(REF/f'L{i}.npy'),strict=True)
    for name,op,keys,arg in graph():
        xs = [t[k] for k in keys]
        if op=='spatial':
            t.update(expand_attention(xs[0],model[22].m[0][1].attn))
        elif op=='conv':
            t[name] = model.get_submodule(arg[1:])(xs[0])
        elif op=='split':
            t[name] = xs[0].chunk(2,dim=1)[arg]
        elif op=='cat':
            t[name] = torch.cat(xs,dim=1)
        elif op=='up':
            t[name] = xs[0].repeat_interleave(2,2).repeat_interleave(2,3)
        elif op=='add':
            t[name] = xs[0]+xs[1]
        else:
            raise ValueError(op)
    for name,y in official.items():
        torch.testing.assert_close(t[name],y,rtol=0,atol=0)
    torch.testing.assert_close(t[PREFIX+'res2'],model[22].m[0](t['L22.split1']),rtol=0,atol=0)
    return {k:v[0].numpy() for k,v in t.items()}


def projection(module, name, x, si, zi):
    f = torch.nn.utils.fusion.fuse_conv_bn_eval(module.conv,module.bn)
    w,b = f.weight.detach().double().numpy(),f.bias.detach().double().numpy()
    k,s = f.kernel_size[0],f.stride[0]
    assert f.stride==(s,s) and s==(2 if name in ('L17','L20') else 1)
    assert f.padding==(k//2,k//2) and f.dilation==(1,1) and k in (1,3)
    assert f.groups==(128 if name==PREFIX+'pe' else 1)
    silu = isinstance(module.act,torch.nn.SiLU)
    assert silu or isinstance(module.act,torch.nn.Identity)
    # The only depthwise op is PE. Expand it diagonally for calibration only.
    filt = w
    if f.groups!=1:
        idx = np.arange(len(w))
        filt = np.zeros((len(w),len(w),k,k))
        filt[idx,idx] = w[:,0]
    xf = x.astype(np.float64)
    out = {}
    if not silu:
        so,zo = jose.out_range(jose.conv_float(xf,filt,b,k,s))
        out = dict(s_out=so,zo=zo)
    p = jose.calib(xf,filt,b,k,s,si,use_silu=silu,zi=zi,**out)
    if f.groups!=1:
        p['w_q'] = p['w_q'][idx,idx][:,None]
    sw = np.maximum(np.abs(w).max((1,2,3)),1e-12)/127
    assert np.abs(p['b_q']).max()<2**31 and np.abs(p['w_q']).max()<=127
    assert 1<=p['m'].min()<=p['m'].max()<=65535 and 1<=p['sh'].min()<=p['sh'].max()<=40
    assert np.all(np.abs(si*sw/p['s_mid'] * (2**p['sh']) - p['m'])<=0.5)
    jose.write_params(p,str(PARAM/name)+'.',quiet=True)
    details = dict(weights_oihw=list(w.shape),weight_scales=sw.tolist(),kernel=k,stride=s,
                   groups=f.groups,activation='SiLU' if silu else 'linear',
                   pre_scale=p['s_mid'],pre_zero=p['zp'])
    return (p['s_out'],p['zo']), details


def main():
    model,inputs,values = fixture()
    fp = controls(model,values)
    PARAM.mkdir(exist_ok=True)
    (D/'inputs').mkdir(exist_ok=True)
    jose.pakai_kalibrasi(None)
    jose.AMAX_PCT,jose.PRE_LO,jose.ASYM_OUT = 99.99,-4.0,True
    nodes,domains = [],{}
    def emit(name,op,keys,domain,ref=None,**params):
        assert name not in domains and domain[0]>0 and -128<=domain[1]<=127
        domains[name] = domain
        ref = ref or name
        nodes.append(dict(name=name,op=op,inputs=keys,scale=domain[0],zero=domain[1],
                          shape=list(fp[ref].shape),reference=ref,**params))

    for name,path in INPUTS.items():
        shutil.copyfile(path,D/'inputs'/path.name)
        emit(name,'input',[],inputs[name],source=str(path.relative_to(ROOT)),sha256=sha(path))
    for name,op,keys,arg in graph():
        src = keys[0]
        domain = domains[src]
        extra = {}
        if op=='conv':
            domain,extra = projection(model.get_submodule(arg[1:]),name,fp[src],*domain)
            extra['module'] = arg
        elif op=='split':
            extra['index'] = arg
        elif op=='add':
            domain = jose.out_range(fp[name].astype(np.float64))
            extra = prev.factors([domains[k][0] for k in keys],domain[0])
        elif op=='cat':
            domain = jose.out_range(*(fp[k].astype(np.float64) for k in keys))
            aligned = []
            for j,k in enumerate(keys):
                if domains[k]!=domain:
                    rq = f'{name}.rq{j}'
                    emit(rq,'requant',[k],domain,k,**prev.factors([domains[k][0]],domain[0]))
                    k = rq
                aligned.append(k)
            keys = aligned
        elif op=='spatial':
            # Reuse L10 formats and dataflow, with coefficients derived from L22.
            cfg = load(ATT/'plan.json')['attention']
            sq = domain[0]
            av = jose.out_range(fp[PREFIX+'av'].astype(np.float64))
            cfg['score_factor'] = prev.factors([sq*sq*model[22].m[0][1].attn.scale],2**-8)
            cfg['av_factor'] = prev.factors([sq],av[0])
            cfg['av_factor']['shift'] += 15
            shutil.copyfile(ATT/'parameters/exp.hex',PARAM/'exp.hex')
            for n in load(ATT/'plan.json')['nodes']:
                key = n['name']
                if key not in ('heads','q','k','v','qk','scores','row_max','distance','exp','denom','prob','av_heads','av','v_map'):
                    continue
                target = domain
                if key=='qk':
                    target = sq*sq,0
                elif key=='av_heads':
                    target = sq/32768,0
                elif key=='av':
                    target = av
                elif key not in ('heads','q','k','v','v_map'):
                    target = n['scale'],n['zero']
                emit(PREFIX+key,'spatial',[PREFIX+s for s in n['inputs']],target)
            continue
        elif op!='up':
            raise ValueError(op)
        emit(name,op,keys,domain,**extra)

    meta = load(GOLD/'meta.json')
    assert (meta['L'],meta['in_base'],meta['n_input_words'])==(16,[0,1600,2400],2800)
    scales = load(GOLD/'quantization.json')['stats']['s_in']
    assert scales==load(GOLD/'detections.json')['s_in']
    for j,(name,src) in enumerate(OUTPUTS.items()):
        # Precompute all 256 conversions to preserve NumPy ties-to-even exactly.
        s,z = domains[src]
        x = (np.arange(-128,128,dtype=np.float64)-z)*s
        lut = quantize.quantize_input(x,scales[j])
        jose.write_hex(lut,PARAM/(name+'.hex'),2,quiet=True)
        emit(name,'head_input',[src],(scales[j],0),src,base_word=meta['in_base'][j])
    convs = [n for n in nodes if n['op']=='conv']
    weights = sum(int(np.prod(n['weights_oihw'])) for n in convs)
    assert weights==sum(m.weight.numel() for i in range(11,23) for m in model[i].modules()
                        if isinstance(m,torch.nn.Conv2d))
    plan = dict(version=1,checkpoint_sha256=sha(prev.MODEL),calibration='P99.99 same-input FP32, PRE_LO=-4',
                convs=len(convs),weights=weights,attention=cfg,lanes=16,input_words=2800,
                frozen={k:sha(GOLD/k) for k in ('quantization.json','meta.json','act_init.hex')},
                parameters={p.name:sha(p) for p in sorted(PARAM.glob('*.hex'))},nodes=nodes)
    (D/'plan.json').write_text(json.dumps(plan,indent=2,allow_nan=False)+'\n')
    print(len(nodes),'nodes,',len(convs),'convolutions,',weights,'weights,',len(plan['parameters']),'HEX files')


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(YOLO_CONFIG_DIR=tmp,MPLCONFIGDIR=tmp)
        main()
