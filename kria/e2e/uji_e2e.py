"""
uji_e2e.py - Akurasi rantai end-to-end @320 (model integer = board) terhadap YOLO26n float.

Untuk tiap gambar uji (letterbox 320):
  float     : YOLO26n float penuh cabang one2one (end2end, tanpa NMS) = cabang head FPGA (acuan, bawaan).
              --acuan one2many: predict() bawaan ultralytics 8.4.x (cabang one2many + NMS, BUKAN cabang FPGA)
  head_int8 : backbone + neck float, hanya head INT8 (kalibrasi tim)          -> galat head saja
  e2e_tim   : backbone INT8 -> neck numpy -> head INT8, kalibrasi head tim (1 gambar)
  e2e_pXX   : sama, kalibrasi head diulang pada fitur rantai kita (N gambar kalibrasi coco128),
              rentang = persentil XX dari |x| (100 = maksimum)
Deteksi dicocokkan satu-satu (IoU > 0,5, kelas sama), conf > 0,25. Gambar kalibrasi dan uji terpisah.

Contoh (dari root repo):
  python kria/e2e/uji_e2e.py --dir D:/kv_data/coco128/images/train2017 --n-cal 32 --n-test 96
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


def iou(p, q):
    x1, y1 = max(p[0], q[0]), max(p[1], q[1])
    x2, y2 = min(p[2], q[2]), min(p[3], q[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - i + 1e-9)


def cocokkan(ref, d):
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
            used.add(bj)
            ious.append(best)
    return len(ious), ious


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--n-cal", type=int, default=32)
    ap.add_argument("--n-test", type=int, default=96)
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--pct", type=float, nargs="+", default=[100.0],
                    help="persentil kalibrasi head, boleh beberapa (100 = maksimum seperti quantize.calibrate tim)")
    ap.add_argument("--acuan", choices=["one2one", "one2many"], default="one2one")
    ap.add_argument("--simpan-kal", default=os.path.join(HERE, "data", "kal_head_feats.pkl"),
                    help="cache fitur kalibrasi head")
    a = ap.parse_args()

    import cv2
    import torch

    files = sorted(glob.glob(os.path.join(a.dir, "*.jpg")))
    cal, test = files[:a.n_cal], files[a.n_cal:a.n_cal + a.n_test] + a.extra
    assert not set(cal) & set(test)

    t0 = time.time()
    ch = R.Rantai()                              # head kalibrasi tim
    print(f"Rantai siap ({time.time()-t0:.0f} s). s_in head tim: {[round(float(s), 5) for s in ch.hd.s_in]}")

    # fitur kalibrasi dari rantai kita (backbone INT8 + neck numpy)
    kal = []
    for fn in cal:
        rgb, *_ = R.letterbox(cv2.imread(fn))
        kal.append([f.astype(np.float64) for f in ch.fitur(rgb)[2]])
    os.makedirs(os.path.dirname(a.simpan_kal), exist_ok=True)
    with open(a.simpan_kal, "wb") as f:
        pickle.dump(kal, f)
    HK = {}
    for pct in a.pct:
        HK[f"e2e_p{pct:g}"] = hk = R.Head(kal, pct)
        print(f"Kalibrasi ulang head p{pct:g}: {len(cal)} gambar, s_in {[round(float(s), 5) for s in hk.s_in]}, "
              f"s_cls {hk.st['s_cls']:.4f} ({time.time()-t0:.0f} s)")

    net = ch.hd.q  # noqa: F841  (pastikan modul tim termuat)
    from ultralytics import YOLO
    model = YOLO(R.PT).model.eval()
    det = model.model[-1]
    cap = {}
    det.register_forward_pre_hook(lambda m, i: cap.__setitem__("x", [t.detach().numpy()[0].astype(np.float64)
                                                                    for t in i[0]]))
    yolo = YOLO(R.PT)
    net = YOLO(R.PT).model.eval()
    net.model[-1].end2end = True          # ultralytics 8.4.x: end2end tidak aktif secara bawaan

    mode = ("head_int8", "e2e_tim") + tuple(HK)
    H = {m: dict(tp=0, nd=0, ious=[]) for m in mode}
    nref = 0
    sat = {m: [] for m in mode[1:]}
    for k, fn in enumerate(test):
        bgr = cv2.imread(fn)
        rgb, r, left, top = R.letterbox(bgr)
        x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float()[None] / 255.0
        with torch.no_grad():
            model(x)
        if a.acuan == "one2many":
            res = yolo.predict(rgb[..., ::-1].copy(), imgsz=R.N, conf=a.conf, verbose=False)[0]
            y = np.c_[res.boxes.xyxy.numpy() * 4, res.boxes.conf.numpy() * 65535, res.boxes.cls.numpy()]
        else:
            with torch.no_grad():
                o = net(x)
            o = (o[0] if isinstance(o, (tuple, list)) else o)[0].numpy()
            y = np.c_[o[:, :4] * 4, o[:, 4] * 65535, o[:, 5]]
        ref = R.baris_ke_deteksi(y, r, left, top, bgr.shape[:2], a.conf)
        nref += len(ref)
        p3q, l5q, feats = ch.fitur(rgb)
        dets = {}
        dets["head_int8"] = ch.hd.jalan(ch.hd.quant(cap["x"]))
        for m, hd in [("e2e_tim", ch.hd)] + list(HK.items()):
            fq = hd.quant(feats)
            sat[m].append(np.mean([np.mean(np.abs(f) >= 127) for f in fq]))
            dets[m] = hd.jalan(fq)
        line = f"[{k+1:3d}/{len(test)}] {os.path.basename(fn):<20} float {len(ref):2d}"
        for m in mode:
            d = R.baris_ke_deteksi(dets[m], r, left, top, bgr.shape[:2], a.conf)
            tp, ious = cocokkan(ref, d)
            H[m]["tp"] += tp
            H[m]["nd"] += len(d)
            H[m]["ious"] += ious
            line += f" | {m} {tp}/{len(ref)} ({len(d)})"
        print(line, flush=True)

    print("=" * 80)
    print(f"Gambar uji: {len(test)} (kalibrasi {len(cal)} gambar terpisah), masukan 320 letterbox, conf > {a.conf}")
    print(f"Deteksi float (acuan cabang {a.acuan}): {nref}")
    for m in mode:
        h = H[m]
        print(f"  {m:<12}: cocok {h['tp']}/{nref} (recall {100*h['tp']/max(nref,1):.1f}%), "
              f"presisi thd float {100*h['tp']/max(h['nd'],1):.1f}%, IoU rata2 "
              f"{np.mean(h['ious']) if h['ious'] else 0:.3f}")
    for m, v in sat.items():
        print(f"  saturasi masukan head ({m}): {100*np.mean(v):.3f}% elemen di batas int8")
    print(f"Waktu total {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
