"""
uji_neck_int8.py - Uji model integer INT8 layer 6-22 (scripts/int8/neck_int8.py) di rantai @320.

  1. Cek jalur float model neck_int8 = PyTorch (layer 16/19/22).
  2. Kalibrasi rentang neck pada gambar kalibrasi [0:n_cal] (maksimum antar gambar), lalu dipakai tetap.
  3. Akurasi pada gambar uji [n_cal:n_cal+n_test] + gambar_tes terhadap YOLO26n float cabang one2one:
       hibrid      : backbone INT8 -> neck float (numpy, = board sekarang) -> head INT8 tim
       neck8_hf    : backbone INT8 -> neck INT8 -> head float           (galat neck INT8)
       neck8_h8    : backbone INT8 -> neck INT8 -> head INT8 tim        (= YOLO seluruhnya di FPGA)
     Galat relatif keluaran neck INT8 terhadap float juga dicetak.

Contoh (dari root repo):
  python kria/e2e/uji_neck_int8.py --dir D:/kv_data/coco128/images/train2017
"""
import argparse
import glob
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rantai as R  # noqa: E402
import neck_int8 as NI  # noqa: E402  (scripts/int8 sudah di sys.path lewat rantai)
from uji_e2e import cocokkan  # noqa: E402
from uji_logit_kelas import head_float  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--n-cal", type=int, default=32)
    ap.add_argument("--n-test", type=int, default=96)
    ap.add_argument("--extra", nargs="*", default=[os.path.join(R.ROOT, "assets", "gambar_tes.jpeg")])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--pct", type=float, default=100.0, help="persentil |aktivasi| per gambar untuk rentang neck")
    ap.add_argument("--simpan", default=os.path.join(HERE, "data", "kal_neck_int8.pkl"))
    a = ap.parse_args()

    import cv2
    import torch
    from ultralytics import YOLO

    files = sorted(glob.glob(os.path.join(a.dir, "*.jpg")))
    cal, test = files[:a.n_cal], files[a.n_cal:a.n_cal + a.n_test] + a.extra
    t0 = time.time()
    ch = R.Rantai()
    hd = ch.hd
    net = YOLO(R.PT).model
    net.fuse()
    net.eval()
    ref = YOLO(R.PT).model.eval()
    ref.model[-1].end2end = True
    cap = {}
    for i in (4, 5, 16, 19, 22):
        net.model[i].register_forward_hook(lambda m, inp, o, i=i: cap.__setitem__(i, o[0].double().numpy()))
    from ultra_adapter import UltraHead
    u = UltraHead(R.PT)
    N = NI.NeckInt8(net, hd.s_in)
    print(f"siap ({time.time()-t0:.0f} s); skala masukan head tim {[round(s, 5) for s in hd.s_in]}")

    def siapkan(fn):
        bgr = cv2.imread(fn)
        rgb, r, left, top = R.letterbox(bgr)
        x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float()[None] / 255.0
        with torch.no_grad():
            net(x)
        p3q, l5q = ch.bb.jalan(R.input_q(rgb))
        return bgr, rgb, r, left, top, x, p3q, l5q

    def neck(p3q, l5q):
        return N.jalan(cap[4], cap[5], p3q, ch.bb.s3, ch.bb.z3, l5q, ch.bb.s5, ch.bb.z5)

    # 1 + 2: kalibrasi (dan cek jalur float terhadap PyTorch)
    N.kal = NI.Kal("record", pct=a.pct)
    dmax = 0.0
    for fn in cal:
        *_, p3q, l5q = siapkan(fn)
        r = neck(p3q, l5q)
        for k, i in (("p3f", 16), ("p4f", 19), ("p5f", 22)):
            dmax = max(dmax, float(np.abs(r[k] - cap[i]).max()))
    print(f"jalur float neck_int8 vs PyTorch (layer 16/19/22, {len(cal)} gambar): selisih maks {dmax:.2e}")
    vals = list(N.kal.vals)
    os.makedirs(os.path.dirname(a.simpan), exist_ok=True)
    with open(a.simpan, "wb") as f:
        pickle.dump(dict(vals=vals, pct=a.pct, n_cal=len(cal)), f)
    N.kal = NI.Kal("apply", vals)
    ops = r["ops"]
    jum = {}
    for o in ops:
        jum[o["op"]] = jum.get(o["op"], 0) + 1
    print(f"kalibrasi neck: {len(cal)} gambar, p{a.pct:g}, {len(vals)} rentang; program {len(ops)} operasi {jum}")

    # 3: akurasi
    mode = ("hibrid", "neck8_hf", "neck8_h8")
    H = {m: dict(tp=0, nd=0, ious=[]) for m in mode}
    rel = {k: [] for k in ("P3", "P4", "P5")}
    nref = 0
    for k, fn in enumerate(test):
        bgr, rgb, r_, left, top, x, p3q, l5q = siapkan(fn)
        with torch.no_grad():
            o = ref(x)
        o = (o[0] if isinstance(o, (tuple, list)) else o)[0].numpy()
        refd = R.baris_ke_deteksi(np.c_[o[:, :4] * 4, o[:, 4] * 65535, o[:, 5]], r_, left, top, bgr.shape[:2], a.conf)
        nref += len(refd)
        rn = neck(p3q, l5q)
        fq = [rn["p3"], rn["p4"], rn["p5"]]
        for s, (nm, i) in enumerate((("P3", 16), ("P4", 19), ("P5", 22))):
            deq = fq[s] * hd.s_in[s]
            rel[nm].append(np.linalg.norm(deq - cap[i]) / np.linalg.norm(cap[i]))
        rows = {
            "hibrid": hd.jalan(hd.quant(ch.fitur(rgb)[2])),
            "neck8_hf": head_float(hd.q, u.head, [fq[s] * hd.s_in[s] for s in range(3)]),
            "neck8_h8": hd.jalan(fq),
        }
        line = f"[{k+1:3d}/{len(test)}] {os.path.basename(fn):<20} float {len(refd):2d}"
        for m in mode:
            d = R.baris_ke_deteksi(rows[m], r_, left, top, bgr.shape[:2], a.conf)
            tp, ious = cocokkan(refd, d)
            H[m]["tp"] += tp
            H[m]["nd"] += len(d)
            H[m]["ious"] += ious
            line += f" | {m} {tp}({len(d)})"
        print(line, flush=True)

    print("=" * 80)
    print(f"Acuan: YOLO26n float cabang one2one. Gambar uji: {len(test)}, masukan 320 letterbox, conf > {a.conf}")
    print(f"Deteksi float (acuan): {nref}")
    for nm, v in rel.items():
        print(f"  galat relatif keluaran neck INT8 {nm} thd float: rata2 {100*np.mean(v):.1f}%, maks {100*np.max(v):.1f}%")
    for m in mode:
        h = H[m]
        rc, pr = h["tp"] / max(nref, 1), h["tp"] / max(h["nd"], 1)
        print(f"  {m:<9}: cocok {h['tp']}/{nref} (recall {100*rc:.1f}%), presisi thd float {100*pr:.1f}%, "
              f"F1 {200*rc*pr/max(rc+pr,1e-9):.1f}, IoU rata2 {np.mean(h['ious']) if h['ious'] else 0:.3f}")
    print(f"Waktu total {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
