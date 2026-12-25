"""
studi_int8.py - Seberapa besar akurasi YOLO26n turun kalau semua conv dihitung INT8?

Simulasi (fake-quant) di PyTorch, tanpa RTL:
  - BatchNorm dilebur ke conv (model.fuse()).
  - Bobot tiap Conv2d dikuantisasi INT8 simetris (per-tensor atau per-channel).
  - Input tiap Conv2d (aktivasi) dikuantisasi INT8 simetris per-tensor, skala dari
    kalibrasi max-abs pada gambar kalibrasi.
  - Operasi lain (matmul attention C2PSA, softmax, upsample, concat) tetap float.

Juga mengukur sebaran aktivasi P3/P4/P5 yang masuk ke head, untuk menilai konversi
Q8.8 -> INT8 dengan geser kanan 8 bit (skala tetap 1.0) yang ada di yolo_top.sv.

Pemakaian (dari root repo):
  python scripts/studi_int8.py --image assets/gambar_tes.jpeg
  python scripts/studi_int8.py --image a.jpg --calib b.jpg c.jpg --imgsz 320

Catatan: kalibrasi dan uji pada gambar yang sama terlalu optimis. Untuk angka
yang bisa dipegang, kalibrasi dengan beberapa gambar lain lalu uji di dataset.
"""
import argparse
import warnings

import numpy as np
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")


def q_sym(x, scale, bits=8):
    qmax = 2 ** (bits - 1) - 1
    return torch.clamp(torch.round(x / scale), -qmax - 1, qmax) * scale


def quantize_weights(model, per_channel):
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            w = m.weight.data
            if per_channel:
                s = w.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-12) / 127
            else:
                s = w.abs().max().clamp(min=1e-12) / 127
            m.weight.data = q_sym(w, s)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def detections(yolo, image, imgsz, conf):
    r = yolo.predict(image, imgsz=imgsz, conf=conf, verbose=False)[0]
    return [(int(b.cls), float(b.conf), b.xyxy[0].tolist()) for b in r.boxes], r.names


def compare(ref, test):
    """Pasangkan deteksi uji ke referensi (kelas sama, IoU terbaik >= 0.5)."""
    used, matched, ious, dconf = set(), 0, [], []
    for c, s, box in ref:
        best, bj = 0.0, -1
        for j, (c2, s2, box2) in enumerate(test):
            if j in used or c2 != c:
                continue
            v = iou(box, box2)
            if v > best:
                best, bj = v, j
        if bj >= 0 and best >= 0.5:
            used.add(bj)
            matched += 1
            ious.append(best)
            dconf.append(abs(s - test[bj][1]))
    return matched, ious, dconf


def run(args):
    from ultralytics import YOLO

    # --- referensi float ---
    ref_model = YOLO(args.weights)
    ref, names = detections(ref_model, args.image, args.imgsz, args.conf)

    # --- sebaran aktivasi P3/P4/P5 (masukan head) ---
    probe = YOLO(args.weights)
    head = probe.model.model[-1]
    feats = {}
    h = head.register_forward_pre_hook(lambda m, inp: feats.update(x=[t.detach() for t in inp[0]]))
    probe.predict(args.image, imgsz=args.imgsz, verbose=False)
    h.remove()

    print(f"\n=== Sebaran aktivasi masukan head (imgsz {args.imgsz}) ===")
    print(f"{'skala':6s} {'bentuk':>16s} {'maks|x|':>8s} {'p99|x|':>7s} {'|x|<0.5':>8s} {'|x|>127':>8s}")
    for name, t in zip(("P3", "P4", "P5"), feats["x"]):
        a = t.abs().flatten().double()
        print(f"{name:6s} {str(tuple(t.shape[1:])):>16s} {a.max():8.2f} {torch.quantile(a[:2_000_000], 0.99):7.2f}"
              f" {100 * (a < 0.5).double().mean():7.1f}% {100 * (a > 127).double().mean():7.2f}%")
    print("  |x|<0.5 : nilai yang menjadi 0 bila INT8 = round(Q8.8 / 256), yaitu skala tetap 1.0")
    print("  |x|>127 : nilai yang tersaturasi pada skala itu")

    # --- INT8 fake-quant ---
    print(f"\n=== Deteksi: float vs INT8 (conf >= {args.conf}) ===")
    print(f"float: {len(ref)} deteksi")
    for c, s, box in ref:
        print(f"   {names[c]:14s} conf={s:.3f}")

    for per_channel in (False, True):
        tag = "per-channel" if per_channel else "per-tensor"
        q = YOLO(args.weights)
        net = q.model
        net.fuse()
        quantize_weights(net, per_channel)

        # Ultralytics menyalin model di dalam predictor, jadi nilai kalibrasi disimpan
        # sebagai atribut modul (ikut tersalin) dan mode diatur lewat satu flag bersama.
        state = {"calib": True}

        def act_hook(m, inp):
            if state["calib"]:
                m._amax = max(getattr(m, "_amax", 0.0), float(inp[0].abs().max()))
                return None
            s = max(getattr(m, "_amax", 0.0), 1e-12) / 127
            return (q_sym(inp[0], s),) + tuple(inp[1:])

        for m in net.modules():
            if isinstance(m, nn.Conv2d):
                m.register_forward_pre_hook(act_hook)

        for img in args.calib or [args.image]:
            q.predict(img, imgsz=args.imgsz, verbose=False)
        state["calib"] = False

        test, _ = detections(q, args.image, args.imgsz, args.conf)
        matched, ious, dconf = compare(ref, test)
        print(f"\nINT8 bobot {tag}: {len(test)} deteksi, cocok dengan float {matched}/{len(ref)}"
              + (f", IoU rata2 {np.mean(ious):.3f}, |selisih conf| rata2 {np.mean(dconf):.3f}" if ious else ""))
        for c, s, box in test:
            print(f"   {names[c]:14s} conf={s:.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", default="assets/gambar_tes.jpeg")
    p.add_argument("--calib", nargs="*", default=None, help="gambar kalibrasi (default: --image)")
    p.add_argument("--weights", default="yolo26n.pt")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    run(p.parse_args())
