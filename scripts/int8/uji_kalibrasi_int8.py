"""
uji_kalibrasi_int8.py - Kalibrasi TETAP vs kalibrasi PER GAMBAR untuk backbone L0-L5 INT8.

Kalibrasi tetap  : rentang aktivasi direkam dari N gambar kalibrasi (maksimum antar gambar),
                   lalu dipakai untuk semua gambar uji. Ini yang realistis di FPGA: bobot, M/SH,
                   dan LUT ditanam di bitstream, tidak bisa dihitung ulang per frame.
Kalibrasi per gambar: rentang dari gambar yang diuji sendiri (batas atas, tidak realistis).

Untuk setiap gambar uji: deteksi float penuh vs deteksi dengan keluaran layer 4 (P3) dan 5
diganti hasil model integer (bit-exact dengan RTL) yang dikembalikan ke float. Gambar kalibrasi
dan gambar uji TIDAK tumpang tindih.

Contoh (dari root repo):
  python scripts/int8/uji_kalibrasi_int8.py --dir D:/kv_data/coco128/images/train2017 --n-cal 32 --n-test 96
Opsi --simpan kalibrasi_640.npy menyimpan rentang tetap (dipakai ekstrak_uji_int8.py --calib-file).
"""
import argparse, glob, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "int8"))
import ekstrak_uji_int8 as E
from ultralytics import YOLO
from PIL import Image

try:
    from ultralytics.utils.nms import non_max_suppression
except ImportError:
    from ultralytics.utils.ops import non_max_suppression

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--dir", required=True, help="folder gambar (.jpg)")
ap.add_argument("--n-cal", type=int, default=32)
ap.add_argument("--n-test", type=int, default=96)
ap.add_argument("--extra", nargs="*", default=[], help="gambar uji tambahan")
ap.add_argument("--size", type=int, default=640)
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--pct", type=float, default=100.0, help="persentil kalibrasi (100 = maksimum)")
ap.add_argument("--simpan", type=str, default=None, help="simpan rentang tetap ke .npy")
a = ap.parse_args()

files = sorted(glob.glob(os.path.join(a.dir, "*.jpg")))
cal, test = files[:a.n_cal], files[a.n_cal:a.n_cal + a.n_test] + a.extra
assert not set(cal) & set(test)
PT = os.path.join(ROOT, "yolo26n.pt")
E.AMAX_PCT = a.pct

net = YOLO(PT).model
net.fuse(); net.eval()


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


def dets(out):
    o = out[0] if isinstance(out, (list, tuple)) else out
    return non_max_suppression(o, conf_thres=a.conf, iou_thres=0.7)[0].numpy()


def iou(p, q):
    x1, y1 = max(p[0], q[0]), max(p[1], q[1]); x2, y2 = min(p[2], q[2]), min(p[3], q[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((p[2]-p[0])*(p[3]-p[1]) + (q[2]-q[0])*(q[3]-q[1]) - i + 1e-9)


def cocokkan(ref, d):
    """Pencocokan rakus satu-satu: IoU > 0.5 dan kelas sama."""
    used, ious = set(), []
    for p in ref:
        best, bj = 0.0, -1
        for j, q in enumerate(d):
            if j in used or int(q[5]) != int(p[5]):
                continue
            v = iou(p, q)
            if v > best:
                best, bj = v, j
        if best > 0.5:
            used.add(bj); ious.append(best)
    return len(ious), ious


t0 = time.time()
vals = E.rekam_kalibrasi(PT, cal, a.size)
print(f"Kalibrasi tetap: {len(cal)} gambar, {len(vals)} rentang, {time.time()-t0:.0f} s")
if a.simpan:
    np.save(a.simpan, np.array(vals))
    print(f"Tersimpan: {a.simpan}")

hasil = {"tetap": dict(tp=0, nd=0, ious=[], rel=[]), "per_gambar": dict(tp=0, nd=0, ious=[], rel=[])}
nref = 0
for k, fn in enumerate(test):
    img = Image.open(fn).convert("RGB").resize((a.size, a.size))
    t = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        ref = dets(forward(t))
    nref += len(ref)
    baris = f"[{k+1:3d}/{len(test)}] {os.path.basename(fn):<20} float {len(ref):2d}"
    for mode in ("tetap", "per_gambar"):
        E.pakai_kalibrasi(vals if mode == "tetap" else None)
        r = E.chain_build(PT, fn, a.size)
        E.pakai_kalibrasi(None)
        (p3q, s3, _, z3), (l5q, s5, _, z5) = r["p3"], r["l5"]
        ov = {4: torch.from_numpy(((p3q - z3) * s3).astype(np.float32)).unsqueeze(0),
              5: torch.from_numpy(((l5q - z5) * s5).astype(np.float32)).unsqueeze(0)}
        with torch.no_grad():
            d = dets(forward(t, ov))
        tp, ious = cocokkan(ref, d)
        h = hasil[mode]
        h["tp"] += tp; h["nd"] += len(d); h["ious"] += ious
        h["rel"].append([s[3] for s in r["stats"]])
        baris += f" | {mode} {tp}/{len(ref)} (det {len(d)})"
    print(baris, flush=True)

print("=" * 78)
print(f"Gambar uji: {len(test)}, deteksi float (acuan): {nref}, conf >= {a.conf}, persentil {a.pct}")
for mode, h in hasil.items():
    rel = np.mean(np.array(h["rel"]), axis=0) * 100
    rec = h["tp"] / max(nref, 1)
    prec = h["tp"] / max(h["nd"], 1)
    print(f"  {mode:<11}: cocok {h['tp']}/{nref} (recall {rec*100:.1f}%), presisi thd float {prec*100:.1f}%, "
          f"IoU rata2 {np.mean(h['ious']) if h['ious'] else 0:.3f}")
    print(f"               galat relatif rata2: " + " ".join(f"L{i}:{v:.1f}%" for i, v in enumerate(rel)))
print(f"Waktu total {time.time()-t0:.0f} s")
