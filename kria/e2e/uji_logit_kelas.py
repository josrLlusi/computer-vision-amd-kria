"""
uji_logit_kelas.py - Simulasi Python: pengaruh presisi logit kelas head terhadap akurasi rantai end-to-end @320.

Masalah: head tim mengkuantisasi logit kelas ke INT8 dengan satu skala s_cls = max|logit| / 127 (~0,93 logit
per LSB). Max |logit| datang dari logit yang sangat NEGATIF (kelas yang jelas tidak ada), sehingga skor
sigmoid hanya bisa 0,28 / 0,50 / 0,72 / ... di sekitar ambang 0,25.

Varian yang dibandingkan (fitur masukan head sama: backbone INT8 -> neck numpy, = board):
  int8_tim     : program head tim apa adanya (golden.py, = RTL = board)
  int16        : layer kelas terakhir disimpan int16 dengan skala s_cls/256 (shift -8, mult sama),
                 skor = round(65535 * sigmoid(v * s)) presisi penuh. Perlu ubah RTL head.
  int8_klipC   : INT8, tetapi s_cls = C/127 (rentang logit dipotong ke +-C, logit < -C jenuh ke -128 =
                 skor ~0). Hanya angka kalibrasi (mult/shift layer terakhir + LUT sigmoid) yang berubah,
                 RTL dan format program SAMA. Dijalankan lewat golden.py asli (bit-exact RTL).
  float_logit  : logit layer terakhir tanpa requant (batas atas untuk presisi logit kelas)
Diagnosis sumber galat (awalan ff_ = fitur float model asli, e2e_ = fitur rantai board):
  ff_headfloat  : fitur float + head float (quantize.fchain/float_post) -> harus ~ acuan
  e2e_headfloat : fitur rantai + head float      -> galat backbone INT8 + neck saja
  ff_int8 / ff_int16 : fitur float + head INT8 tim / head INT8 dengan logit kelas int16
Top-k antar skala tetap memakai satu skala bersama di semua varian.

Acuan (--acuan):
  one2one  (bawaan): YOLO26n float cabang one2one (end2end, tanpa NMS) = cabang yang dijalankan head FPGA.
           Di ultralytics 8.4.x end2end TIDAK aktif secara bawaan; predict() memakai cabang one2many + NMS.
  one2many : predict() bawaan (cabang lain, dipakai uji_e2e.py versi awal) - hanya untuk perbandingan.

Contoh (dari root repo):
  python kria/e2e/uji_logit_kelas.py --dir D:/kv_data/coco128/images/train2017 --klip 8 12 16 24
"""
import argparse
import copy
import glob
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rantai as R  # noqa: E402
from uji_e2e import cocokkan  # noqa: E402


def lapisan_kelas_akhir(P):
    cb = {s[0] for s in P.scales}
    return [i for i, Ly in enumerate(P.layers) if Ly.out_base in cb and not Ly.sat16]


def jalan_lebar(P, fq, mode, K=100):
    """Seperti golden.golden_layers + golden.post, tetapi logit kelas akhir disimpan lebar.
    mode 'int16': requant shift-8 lalu clamp int16 (skala s_cls/256); mode 'float': tanpa requant."""
    import golden as g
    akhir = set(lapisan_kelas_akhir(P))
    act = g.set_inputs(P, fq)
    box = np.zeros(P.box_words, dtype=np.int64)
    logit = {}
    for i, Ly in enumerate(P.layers):
        x = g.read_tensor(act, Ly.in_base, Ly.cin, Ly.H, Ly.W, P.L)
        if i in akhir:
            acc = g.np_conv_acc(x, Ly)
            t = (acc + Ly.bias[:, None, None]) * Ly.mult[:, None, None]
            sh = Ly.shift[:, None, None]
            if mode == "int16":
                sh = sh - 8
                v = g.clamp_bits((t + (np.int64(1) << (sh - 1))) >> sh, 16).astype(np.float64)
            else:
                v = t / (2.0 ** sh) * 256.0                    # satuan sama dengan int16 (s_cls/256)
            logit[Ly.out_base] = v
            continue
        y = g.run_layer_np(x, Ly)
        if Ly.sat16:
            box[Ly.out_base:Ly.out_base + Ly.H * Ly.W * 4] = y.reshape(4, -1).T.reshape(-1)
        else:
            g.write_tensor(act, Ly.out_base, y, P.L)
    # pasca-proses = golden.post, skor dari sigmoid presisi penuh
    s16 = P._s_cls / 256.0
    nc, FB = P.nc, P.FB
    cells, L_all = [], []
    for s, (cb, bb, H, W, sh, cwn) in enumerate(P.scales):
        lg = logit[cb]
        for y in range(H):
            for x in range(W):
                cells.append((s, y, x))
                L_all.append(lg[:, y, x])
    k = min(K, len(cells))
    best = [float(l.max()) for l in L_all]
    order1 = sorted(range(len(cells)), key=lambda i: (-best[i], i))[:k]
    flat = [(float(L_all[order1[j]][c]), j * nc + c) for j in range(len(order1)) for c in range(nc)]
    order2 = sorted(flat, key=lambda t: (-t[0], t[1]))[:k]
    rows = []
    for v, f in order2:
        j, c = divmod(f, nc)
        s, y, x = cells[order1[j]]
        cb, bb, H, W, sh, cwn = P.scales[s]
        d = [int(box[bb + (y * W + x) * 4 + ch]) for ch in range(4)]
        ax, ay = ((2 * x + 1) << (FB - 1)), ((2 * y + 1) << (FB - 1))
        corners = [ax - d[0], ay - d[1], ax + d[2], ay + d[3]]
        pix = [g.to_i16((cv << sh) >> (FB - 2)) for cv in corners]
        rows.append(pix + [int(round(65535.0 / (1.0 + np.exp(-v * s16)))), c])
    return np.array(rows, dtype=np.int64)


def head_float(q, head, feats, K=100):
    """Head float (BN terlipat) -> baris format head (seperempat piksel, skor u16, kelas)."""
    box = [q.fchain(head["box"][s], feats[s])[-1][1] for s in range(3)]
    cls = [q.fchain(head["cls"][s], feats[s])[-1][1] for s in range(3)]
    r = q.float_post(box, cls, K)
    return np.c_[r[:, :4] * 4, r[:, 4] * 65535, r[:, 5]]


def program_klip(hd, C):
    """Program head tim dengan s_cls = C/127 (hanya layer kelas akhir + LUT sigmoid yang berubah)."""
    st = copy.deepcopy(hd.st)
    st["s_cls"] = C / 127.0
    import cv2
    from ultra_adapter import UltraHead
    u = UltraHead(R.PT)
    feats0, _ = u.features(cv2.imread(os.path.join(R.ROOT, "assets", "gambar_tes.jpeg")), R.N)
    P = hd.q.build_program(u.head, st, feats0, u.nc, FB=5, lanes=16)
    # pastikan hanya layer kelas akhir yang berbeda dari program tim
    beda = [i for i, (a, b) in enumerate(zip(hd.P.layers, P.layers))
            if not (np.array_equal(a.mult, b.mult) and np.array_equal(a.shift, b.shift)
                    and np.array_equal(a.w, b.w) and np.array_equal(a.bias, b.bias))]
    assert set(beda) <= set(lapisan_kelas_akhir(P)), beda
    assert np.array_equal(hd.P.wgt, P.wgt) and hd.P.prog == P.prog
    return P


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--n-cal", type=int, default=32, help="dilewati (sama dengan uji_e2e.py)")
    ap.add_argument("--n-test", type=int, default=96)
    ap.add_argument("--extra", nargs="*", default=[os.path.join(R.ROOT, "assets", "gambar_tes.jpeg")])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--klip", type=float, nargs="*", default=[8, 12, 16, 24])
    ap.add_argument("--acuan", choices=["one2one", "one2many"], default="one2one")
    a = ap.parse_args()

    import cv2
    from ultralytics import YOLO

    files = sorted(glob.glob(os.path.join(a.dir, "*.jpg")))
    test = files[a.n_cal:a.n_cal + a.n_test] + a.extra
    t0 = time.time()
    ch = R.Rantai()
    hd = ch.hd
    hd.P._s_cls = hd.st["s_cls"]
    print(f"s_cls tim {hd.st['s_cls']:.4f} logit/LSB (max |logit| kalibrasi {hd.st['cls_max']:.1f}); "
          f"lapisan kelas akhir: {lapisan_kelas_akhir(hd.P)}")
    PK = {}
    for C in a.klip:
        PK[f"int8_klip{C:g}"] = program_klip(hd, C)
        print(f"  int8_klip{C:g}: s_cls {C/127:.4f} logit/LSB, program sama kecuali layer kelas akhir + LUT sigmoid")
    yolo = YOLO(R.PT)
    import torch
    net = YOLO(R.PT).model.eval()
    net.model[-1].end2end = True
    from ultra_adapter import UltraHead
    u = UltraHead(R.PT)

    import golden as g
    mode = ["int8_tim", "int16", "float_logit"] + list(PK) + ["ff_headfloat", "e2e_headfloat", "ff_int8", "ff_int16"]
    H = {m: dict(tp=0, nd=0, ious=[]) for m in mode}
    nref = 0
    for k, fn in enumerate(test):
        bgr = cv2.imread(fn)
        rgb, r, left, top = R.letterbox(bgr)
        if a.acuan == "one2many":
            res = yolo.predict(rgb[..., ::-1].copy(), imgsz=R.N, conf=a.conf, verbose=False)[0]
            y = np.c_[res.boxes.xyxy.numpy() * 4, res.boxes.conf.numpy() * 65535, res.boxes.cls.numpy()]
        else:
            x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float()[None] / 255.0
            with torch.no_grad():
                o = net(x)
            o = (o[0] if isinstance(o, (tuple, list)) else o)[0].numpy()
            y = np.c_[o[:, :4] * 4, o[:, 4] * 65535, o[:, 5]]
        ref = R.baris_ke_deteksi(y, r, left, top, bgr.shape[:2], a.conf)
        nref += len(ref)
        fe = ch.fitur(rgb)[2]
        fq = hd.quant(fe)
        ff, _ = u.features(bgr, R.N)
        fqf = hd.quant(ff)
        rows = {"int8_tim": hd.jalan(fq),
                "int16": jalan_lebar(hd.P, fq, "int16"),
                "float_logit": jalan_lebar(hd.P, fq, "float")}
        rows["ff_headfloat"] = head_float(hd.q, u.head, ff)
        rows["e2e_headfloat"] = head_float(hd.q, u.head, [f.astype(np.float64) for f in fe])
        rows["ff_int8"] = hd.jalan(fqf)
        rows["ff_int16"] = jalan_lebar(hd.P, fqf, "int16")
        for m, P in PK.items():
            act, box = g.golden_layers(P, g.set_inputs(P, fq))
            rows[m] = np.array(g.post(act, box, P, 100), dtype=np.int64)
        line = f"[{k+1:3d}/{len(test)}] {os.path.basename(fn):<20} float {len(ref):2d}"
        for m in mode:
            d = R.baris_ke_deteksi(rows[m], r, left, top, bgr.shape[:2], a.conf)
            tp, ious = cocokkan(ref, d)
            H[m]["tp"] += tp
            H[m]["nd"] += len(d)
            H[m]["ious"] += ious
            line += f" | {m} {tp}({len(d)})"
        print(line, flush=True)

    print("=" * 80)
    print(f"Acuan: YOLO26n float cabang {a.acuan}. Gambar uji: {len(test)}, masukan 320 letterbox, conf > {a.conf}")
    print(f"Deteksi float (acuan): {nref}")
    for m in mode:
        h = H[m]
        print(f"  {m:<13}: cocok {h['tp']}/{nref} (recall {100*h['tp']/max(nref,1):.1f}%), "
              f"presisi thd float {100*h['tp']/max(h['nd'],1):.1f}%, IoU rata2 "
              f"{np.mean(h['ious']) if h['ious'] else 0:.3f}")
    print(f"Waktu total {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
