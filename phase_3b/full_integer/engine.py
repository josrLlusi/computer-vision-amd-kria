"""Replay the saved 160x160 plans on new pixels without changing any quantizer."""
import hashlib
import json
import sys
import numpy as np

from frozen_head import B, GOLD, NECK, PORTS, load_head, run_head

sys.path.insert(0, str(B/'integer_l10'))
from replay import base, depthwise, spatial

BB = B/'backbone_int8'
STAGES = (B/'integer_l6_l9', B/'integer_l10', NECK)


def read(path):
    return json.loads(path.read_text())


def verify_frozen():
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled for numerical checks')
    for folder in (BB,*STAGES,GOLD.parent):
        for line in (folder/'SHA256SUMS').read_text().splitlines():
            expected,name = line.split(maxsplit=1)
            if folder==GOLD.parent:
                needed = name in ('run.json','160/quantization.json') or name in {
                    '160/'+stem+'.hex' for stem in ('prog','par','sig','lut','wgt')}
            else:
                needed = name in ('metrics.json','plan.json') or name.endswith('.hex')
            if needed:
                path = folder/name
                assert hashlib.sha256(path.read_bytes()).hexdigest()==expected, path


def clip_table(lut, s_in, zi, s_out, zo, silu):
    """Offline diagnostic only. Verify all 256 codes and cache *unclamped* integers."""
    x = (np.arange(-128,128)-zi)*s_in
    if silu:
        x = x/(1+np.exp(-x))
    raw = np.rint(x/s_out).astype(np.int64)+zo
    np.testing.assert_array_equal(base.sat(raw),lut)
    return raw


class Engine:
    def __init__(self):
        verify_frozen()
        self.head = load_head()
        self.tables = {}
        self.params = {}
        q = read(GOLD/'quantization.json')
        for i, (layer,meta) in enumerate(zip(self.head.layers,q['layers'])):
            if layer.act:
                self.tables[f'head.{i}'] = clip_table(layer.lut,meta['pre_scale'],0,meta['post_scale'],0,True)

        self.first = read(BB/'metrics.json')['convolutions']
        for key, desc in self.first.items():
            shape = desc['weight_shape']
            p = base.load_params(dict(name=str(BB/'vectors'/key.rstrip('.')),weights_oihw=shape,
                                      kernel=shape[-1],stride=2 if key.count('.')==1 else 1))
            assert p['zi']==desc['zi']
            self.params[key] = p
            self.tables[key] = clip_table(p['lut'],desc['s_mid'],desc['zp'],desc['s_out'],desc['zo'],True)

        self.plans = []
        self.exp = {}
        self.ports = {}
        for folder in STAGES:
            plan = read(folder/'plan.json')
            nodes = {n['name']:n for n in plan['nodes']}
            self.plans.append((folder,nodes,plan.get('attention')))
            path = folder/'parameters'
            if 'attention' in plan:
                self.exp[folder] = np.frombuffer(bytes.fromhex((path/'exp.hex').read_text()),'>u2').astype(np.int64)
            for name,n in nodes.items():
                if n['op']=='conv':
                    p = base.load_params(dict(n,name=str(path/name)))
                    assert p['zi']==nodes[n['inputs'][0]]['zero'] and name not in self.params
                    self.params[name] = p
                    self.tables[name] = clip_table(p['lut'],n['pre_scale'],n['pre_zero'],
                                                   n['scale'],n['zero'],n['activation']=='SiLU')
                elif n['op']=='head_input':
                    j = PORTS.index(name)
                    src = nodes[n['inputs'][0]]
                    assert n['zero']==0 and n['scale']==q['stats']['s_in'][j]
                    assert n['base_word']==self.head.in_base[j]
                    lut = np.frombuffer(bytes.fromhex((path/(name+'.hex')).read_text()),np.int8)
                    self.ports[name] = lut
                    self.tables[name] = clip_table(lut,src['scale'],src['zero'],n['scale'],0,False)

    def convolve(self,x,key,stats,groups=1):
        fn = depthwise if groups!=1 else base.conv
        y,taps,details = fn(x,self.params[key])
        indices = taps['pre'].astype(np.int16)+128
        details['lut_clips'] = base.counts(self.tables[key][indices])
        stats[key] = details
        return y

    def backbone(self,rgb,stats):
        # Divide by odd 255. No half ties are possible for uint8 pixels.
        x = ((rgb.transpose(2,0,1).astype(np.int32)*127+127)//255).astype(np.int8)
        data = {'input':x}
        for i in range(6):
            key = f'L{i}i8.'
            if i in (2,4):
                a = self.convolve(x,key+'cv1.',stats)
                branch = a[len(a)//2:]
                t = self.convolve(branch,key+'m0.cv1.',stats)
                u = self.convolve(t,key+'m0.cv2.',stats)
                raw = branch.astype(np.int64)+u-self.first[key+'cv1.']['zo']
                stats[key+'add'] = dict(add_clips=base.counts(raw))
                x = np.concatenate((a,base.sat(raw)))
                key += 'cv2.'
            x = self.convolve(x,key,stats)
            data[f'L{i}'] = x
        return data

    def stage(self,folder,nodes,cfg,data,stats):
        prefix = 'L22.psa.' if folder==NECK else ''
        local = {}
        for name,n in nodes.items():
            op,keys = n['op'],n['inputs']
            xs = [local[k] for k in keys]
            zeros = [nodes[k]['zero'] for k in keys]
            if op=='input':
                y = data[name]  # current image only
            elif op=='conv':
                y = self.convolve(xs[0],name,stats,n.get('groups',1))
            elif op in ('requant','add'):
                y,_,info = base.merge(xs,zeros,n['m'],n['shift'],n['zero'])
                info[op+'_clips'] = info.pop('clips')
                stats[name] = info
            elif op=='cat':
                y = np.concatenate(xs)
            elif op=='split':
                y = np.split(xs[0],2)[n['index']]
            elif op=='up':
                y = xs[0].repeat(2,axis=1).repeat(2,axis=2)
            elif op=='pool':
                y = base.pool(xs[0])
            elif name==prefix+'heads':
                values,info = spatial(xs[0],zeros[0],nodes[prefix+'av']['zero'],cfg,self.exp[folder])
                local.update({prefix+k:v for k,v in values.items()})
                raw = values['scores_raw']
                info['score_clips'] = dict(low=int((raw < -32768).sum()),high=int((raw>32767).sum()),total=raw.size)
                info['qk_peak'] = int(np.abs(values['qk']).max())
                info['av_peak'] = int(np.abs(values['av_heads']).max())
                stats[name] = info
                y = local[name]
            elif name in local:
                y = local[name]
            elif op=='head_input':
                idx = xs[0].astype(np.int16)+128
                y = self.ports[name][idx]
                stats[name] = {name+'_clips':base.counts(self.tables[name][idx])}
            else:
                raise ValueError((name,op))
            assert list(y.shape)==n.get('shape',n.get('shape_chw')) and y.dtype.kind in 'iu',name
            local[name] = y
        data.update({k:v for k,v in local.items() if k in PORTS or (k.startswith('L') and k[1:].isdigit())})

    def infer(self,rgb):
        """Integer-only network including decoding. Return taps, diagnostics and Head RAM/rows."""
        assert rgb.dtype==np.uint8 and rgb.shape==(160,160,3)
        stats = {}
        data = self.backbone(rgb,stats)
        for plan in self.plans:
            self.stage(*plan,data,stats)
        result = run_head(self.head,data,stats,self.tables)
        return data,stats,result
