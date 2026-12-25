"""Pack verified Phase 3B exports. Every pretrained result is checked against disk."""
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
B = ROOT/'phase_3b'
sys.path.insert(0,str(B/'full_integer'))
from engine import Engine, BB, STAGES

rng = np.random.default_rng(35)
cases = []


def write_words(f,a):
    for row in np.ascontiguousarray(a,dtype=np.int8).reshape(-1,8):
        f.write(row[::-1].tobytes().hex()+'\n')


def packed(x):
    return np.pad(x.transpose(1,2,0),((0,0),(0,0),(0,-len(x)%8)))


def emit(name,x,p,s=1,dw=False,source=None,chain=False,stalls=True):
    """Independent int64 oracle, including taps before saturation and LUT."""
    cin,h,w = x.shape
    weight = p['w_q']
    cout,ic,k,_ = weight.shape
    assert ic==(1 if dw else cin) and (not dw or cin==cout)
    z = int(p['zi'])
    padded = np.pad(x.astype(np.int64),((0,0),(k//2,k//2),(k//2,k//2)),constant_values=z)
    patches = np.lib.stride_tricks.sliding_window_view(padded,(k,k),axis=(1,2))[:,::s,::s]
    if dw:
        acc = np.einsum('cyxij,cij->cyx',patches,weight[:,0])
    else:
        acc = np.einsum('cyxij,ocij->oyx',patches,weight)
    acc += p['b_q'][:,None,None]
    assert np.abs(acc).max()<2**31
    divisor = (1<<p['sh'])[:,None,None]
    raw = (acc*p['m'][:,None,None]+divisor//2)//divisor
    pre = raw.clip(-128,127)
    y = p['lut'][pre+128].astype(np.int8)
    if source:
        for suffix,a in (('',y),('.acc',acc),('.pre',pre)):
            path = source.parent/(source.name+suffix+'.npy')
            if suffix and source.parent==BB/'vectors':
                continue
            np.testing.assert_array_equal(a,np.load(path))
        y = np.load(source.with_suffix('.npy') if '.' not in source.name else Path(str(source)+'.npy'))
    n = len(cases)
    g = (cout+7)//8
    ciw = (cin+7)//8
    if dw:
        weights = np.pad(weight[:,0],((0,-cout%8),(0,0),(0,0))).reshape(g,8,k,k).transpose(0,2,3,1)
    else:
        weights = np.pad(weight,((0,-cout%8),(0,-cin%8),(0,0),(0,0))).transpose(0,2,3,1)
    with open(f'{n}.mem','w') as f:
        if not chain:
            f.write('@200\n')  # byte address 0x1000
            write_words(f,packed(x))
        f.write('@20000\n')
        write_words(f,weights)
        f.write('@30000\n')
        for i in range(g*8):
            par = ((int(p['b_q'][i])&0xffffffff) | (int(p['m'][i])<<32) |
                   (int(p['sh'][i])<<48)) if i<cout else 1<<48
            f.write(f'{par:016x}\n')
        f.write('@32000\n')
        write_words(f,p['lut'])
    with open(f'{n}.gold','w') as f:
        write_words(f,packed(y))
    with open(f'{n}.taps','w') as f:
        for a,b in zip(acc.transpose(1,2,0).flat,pre.transpose(1,2,0).flat):
            f.write(f'{int(a)&0xffffffff:08x}{int(b)&255:02x}\n')
    oh,ow = y.shape[1:]
    tiles = (oh+3)//4
    rows = sum(min(h,(r+3)*s+1+k//2)-max(0,r*s-k//2) for r in range(0,oh,4))
    reads = dict(lut=32,input=rows*w*ciw,weights=tiles*weights.size//8,params=tiles*g*8)
    writes = oh*ow*g
    taps = k*k*(1 if dw else ciw)
    cycles = 1+tiles*(1+3*g)+2*(sum(reads.values())+writes)+y.size*(10+taps)
    rec = dict(id=n,name=name,source=str(source.relative_to(ROOT))+'.npy' if source else None,
               input_chw=list(x.shape),output_chw=list(y.shape),zero=z,kernel=k,stride=s,
               depthwise=dw,chained=chain,stalls=stalls,read_words=reads,write_words=writes,
               ideal_cycles=cycles,clip_low=int((raw<-128).sum()),clip_high=int((raw>127).sum()),
               peak_acc=int(np.abs(acc).max()))
    cases.append(rec)
    fields = [n,name,h,w,cin,cout,k,s,int(dw),z,int(chain),int(stalls),sum(reads.values()),writes,cycles]
    with open('cases.txt','a') as f:
        print(*fields,file=f)


def synthetic(name,h,w,cin,cout,k,s,dw=False):
    draw = lambda shape:rng.integers(-128,128,size=shape,dtype=np.int64)
    p = dict(w_q=draw((cout,1 if dw else cin,k,k)),m=rng.integers(32768,65536,cout),
             sh=rng.integers(20,30,cout),zi=73,b_q=draw(cout)*123,lut=rng.permutation(256)-128)
    emit(name,draw((cin,h,w)).astype(np.int8),p,s,dw)


def main():
    Path('cases.txt').write_text('')
    # Odd positive/negative halves, exact saturation thresholds, shift=40.
    x = np.array([[[1,0,-1,127,-128]]],np.int8)
    b = np.array([0,2,-2,-4,254,256,-256,-258,2**29,-2**29,0])
    p = dict(w_q=np.ones((11,1,1,1),np.int64),m=np.array([1]*8+[65535]*3),
             sh=np.array([1]*8+[40,40,1]),zi=-7,b_q=b,lut=np.arange(-128,128))
    emit('ties',x,p,stalls=False)
    synthetic('odd_dense',9,7,11,13,3,1)
    synthetic('odd_dw',11,9,11,11,3,2,True)
    synthetic('dw_point',3,5,9,9,1,1,True)
    synthetic('stride_point',9,13,9,5,1,2)
    synthetic('one_pixel',1,1,3,1,3,2)
    synthetic('max_filter',9,14,512,8,3,2)
    synthetic('max_width',1,256,1,9,1,1)
    synthetic('max_height',256,1,1,1,3,2)
    synthetic('max_outputs',1,1,8,512,1,1)
    engine = Engine()
    rgb = np.load(B/'reference/input_rgb.npy')
    x = ((rgb.astype(np.int32)*127+127)//255).astype(np.int8).transpose(2,0,1)
    assert x.transpose(1,2,0).tobytes()==bytes.fromhex((BB/'vectors/i8_input.hex').read_text())
    emit('L0',x,engine.params['L0i8.'],2,source=BB/'vectors/L0',stalls=False)
    for i,names in enumerate([['L6.m.0.m.0.cv1','L9.cv2'],['qkv','pe','proj'],
                              ['L16','L17','L22.psa.qkv','L22.psa.pe','L22.psa.proj']]):
        folder = STAGES[i]
        nodes = {n['name']:n for n in json.loads((folder/'plan.json').read_text())['nodes']}
        for key in names:
            desc = nodes[key]
            x = np.load(folder/'golden'/(desc['inputs'][0]+'.npy'))
            assert engine.params[key]['zi']==nodes[desc['inputs'][0]]['zero']
            emit(('L10.' if i==1 else '')+key,x,engine.params[key],desc['stride'],
                 desc.get('groups',1)>1,folder/'golden'/key,chain=key=='L17',stalls=key!='L9.cv2')
    Path('vectors.json').write_text(json.dumps(cases,indent=2)+'\n')
    print(len(cases),'cases;',sum(c['ideal_cycles'] for c in cases),'cycles before stalls')


if __name__=='__main__':
    main()
