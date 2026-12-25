"""
analisis_sumber_galat.py - Dari mana galat INT8 backbone L0-L5 berasal? (fake-quant PyTorch, 640x640)
  1. hanya bobot dikuantisasi (int8 / int6 per saluran), aktivasi float
  2. hanya keluaran Conv dikuantisasi, dengan beberapa format int8:
     simetris/tensor, simetris/tensor p99.99, asimetris/tensor, simetris/saluran, asimetris/saluran
Kalibrasi = rentang gambar itu sendiri. Gambar: coco128 no. 32..37 (di luar set kalibrasi).
Contoh (dari root repo): python scripts/int8/analisis_sumber_galat.py D:/kv_data/coco128/images/train2017
"""
import sys
import glob, copy, warnings; warnings.filterwarnings("ignore")
import numpy as np, torch
from ultralytics import YOLO
from PIL import Image
base = YOLO("yolo26n.pt").model; base.fuse(); base.eval()
imgs = sorted(glob.glob(sys.argv[1] + "/*.jpg"))[32:38]
def wq(net, bits=8):
    n = copy.deepcopy(net)
    for m in n.model[:6].modules():
        if isinstance(m, torch.nn.Conv2d):
            w = m.weight.data; s = w.abs().flatten(1).max(1)[0].clamp(min=1e-12)/(2**(bits-1)-1)
            m.weight.data = torch.round(w/s[:,None,None,None])*s[:,None,None,None]
    return n
def run(net, t, actq=None):
    outs = []
    hooks = []
    if actq:
        for m in net.model[:6].modules():
            if type(m).__name__ == "Conv":
                hooks.append(m.register_forward_hook(lambda mod, i, o: actq(o)))
    with torch.no_grad():
        for i in range(6): t = net.model[i](t); outs.append(t[0].double().numpy())
    for h in hooks: h.remove()
    return outs
def aq(o):   # per-tensor simetris 8 bit
    s = o.abs().max()/127; return torch.round(o/s)*s
cfg = {"bobot int8 saja": (wq(base), None), "aktivasi int8 saja (keluaran Conv)": (base, aq),
       "bobot int6": (wq(base, 6), None)}
res = {k: [] for k in cfg}
for f in imgs:
    img = Image.open(f).convert("RGB").resize((640, 640))
    t = torch.from_numpy(np.asarray(img, dtype=np.float32)/255.).permute(2,0,1).unsqueeze(0)
    ref = run(base, t)
    for k, (n, a) in cfg.items():
        o = run(n, t, a); res[k].append([np.linalg.norm(x-r)/np.linalg.norm(r) for x, r in zip(o, ref)])
for k, v in res.items():
    print(f"{k:<36}" + " ".join(f"L{i}:{x*100:.1f}%" for i, x in enumerate(np.mean(v, 0))))
print("--- aktivasi saja, variasi format ---")
def asym(o):
    lo, hi = o.min(), o.max(); s = (hi-lo)/255; zp = torch.round(-lo/s)-128
    return (torch.clamp(torch.round(o/s)+zp, -128, 127)-zp)*s
def perch(o):
    s = o.abs().amax(dim=(0,2,3), keepdim=True).clamp(min=1e-9)/127; return torch.round(o/s)*s
def asym_ch(o):
    lo = o.amin(dim=(0,2,3), keepdim=True); hi = o.amax(dim=(0,2,3), keepdim=True)
    s = ((hi-lo)/255).clamp(min=1e-9); zp = torch.round(-lo/s)-128
    return (torch.clamp(torch.round(o/s)+zp, -128, 127)-zp)*s
def sym_p(o):
    a = torch.quantile(o.abs().flatten()[::7].float(), 0.9999); s = a/127
    return torch.clamp(torch.round(o/s), -127, 127)*s
cfg2 = {"simetris/tensor": aq, "simetris/tensor p99.99": sym_p, "asimetris/tensor": asym,
        "simetris/saluran": perch, "asimetris/saluran": asym_ch}
res = {k: [] for k in cfg2}
for f in imgs:
    img = Image.open(f).convert("RGB").resize((640, 640))
    t = torch.from_numpy(np.asarray(img, dtype=np.float32)/255.).permute(2,0,1).unsqueeze(0)
    ref = run(base, t)
    for k, a in cfg2.items():
        o = run(base, t, a); res[k].append([np.linalg.norm(x-r)/np.linalg.norm(r) for x, r in zip(o, ref)])
for k, v in res.items():
    print(f"{k:<36}" + " ".join(f"L{i}:{x*100:.1f}%" for i, x in enumerate(np.mean(v, 0))))
