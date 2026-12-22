"""
uji_deteksi_int8.py - Bandingkan deteksi YOLO26n:
  float penuh  vs  backbone L0-L5 INT8 (model integer bit-exact dengan RTL) + layer 6..23 float.
Keluaran layer 4 (P3) dan 5 diganti hasil INT8 yang sudah dikembalikan ke float (int8 x skala).

Contoh (dari root repo):
  python scripts/int8/uji_deteksi_int8.py assets/gambar_tes.jpeg 100 99.99
Argumen setelah gambar = persentil kalibrasi yang dicoba (100 = maksimum).
Catatan: kalibrasi dihitung dari gambar yang sama dengan yang diuji.
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "int8"))
import ekstrak_uji_int8 as E
from ultralytics import YOLO
from PIL import Image

IMG = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "assets", "gambar_tes.jpeg")
SIZE = 640
net = YOLO(os.path.join(ROOT, "yolo26n.pt")).model
net.fuse(); net.eval()
names = net.names

def forward(x, override=None):
    y = []
    for m in net.model:
        if m.f != -1:
            x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
        x = m(x)
        if override and m.i in override:
            x = override[m.i]
        y.append(x)
    return x

try:
    from ultralytics.utils.nms import non_max_suppression
except ImportError:
    from ultralytics.utils.ops import non_max_suppression

def dets(out, conf=0.25):
    o = out[0] if isinstance(out, (list, tuple)) else out     # [1, 84, 8400]
    return non_max_suppression(o, conf_thres=conf, iou_thres=0.7)[0].numpy()   # [N, 6]

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)

img = Image.open(IMG).convert("RGB").resize((SIZE, SIZE))
t = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
with torch.no_grad():
    ref = dets(forward(t))
print(f"Float: {len(ref)} deteksi: " + ", ".join(f"{names[int(d[5])]} {d[4]:.2f}" for d in ref))

for pct in [float(p) for p in (sys.argv[2:] or ["100", "99.999", "99.99", "99.9"])]:
    E.AMAX_PCT = pct
    r = E.chain_build(os.path.join(ROOT, "yolo26n.pt"), IMG, SIZE)
    (p3q, s3, _, z3), (l5q, s5, _, z5) = r["p3"], r["l5"]
    ov = {4: torch.from_numpy(((p3q - z3) * s3).astype(np.float32)).unsqueeze(0),
          5: torch.from_numpy(((l5q - z5) * s5).astype(np.float32)).unsqueeze(0)}
    with torch.no_grad():
        d = dets(forward(t, ov))
    match, ious, dconf = 0, [], []
    for a in ref:
        best = max(((iou(a, b), b) for b in d if int(b[5]) == int(a[5])), default=(0, None), key=lambda z: z[0])
        if best[0] > 0.5:
            match += 1; ious.append(best[0]); dconf.append(best[1][4] - a[4])
    rel = " ".join(f"L{i}:{x[3]*100:.1f}%" for i, *_, x in [(s[0], s) for s in r["stats"]])
    print(f"persentil {pct:>7}: cocok {match}/{len(ref)}, deteksi INT8 {len(d)}, IoU rata2 {np.mean(ious) if ious else 0:.3f}, "
          f"selisih conf rata2 {np.mean(dconf) if dconf else 0:+.3f} | galat {rel}")
