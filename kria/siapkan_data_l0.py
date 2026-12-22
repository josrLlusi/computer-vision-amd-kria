"""
siapkan_data_l0.py - Data untuk uji layer 0 (Q16.16) di Kria KV260

Menghasilkan di kria/data/:
  Untuk Vivado (dibaca saat sintesis):
    L0.w.hex, L0.b.hex, sigmoid_lut.hex
  Untuk board (diunggah ke Jupyter bersama .bit dan .hwh):
    l0_input.npy   int32 [H*W*3]          masukan Q16.16, urutan piksel lalu saluran
    l0_gold.npy    int32 [H/2*W/2*16]     keluaran yang diharapkan (bit-exact dengan RTL)
    l0_ref.npy     float32 [H/2,W/2,16]   keluaran PyTorch float (pembanding akurasi)

Contoh (dari root repo):
  python kria/siapkan_data_l0.py --yolo yolo26n.pt --image assets/gambar_tes.jpeg --size 640
Ukuran --size harus sama dengan IMG saat build Vivado.
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from ekstrak_uji_backbone import (LUT, conv_fixed, hwc, load_image, load_yolo,  # noqa: E402
                                  to_q16, torch_forward, write_hex)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yolo", default=os.path.join(ROOT, "yolo26n.pt"))
    ap.add_argument("--image", default=os.path.join(ROOT, "assets", "gambar_tes.jpeg"))
    ap.add_argument("--size", type=int, default=640, help="lebar = tinggi citra (genap)")
    ap.add_argument("--out", default=os.path.join(ROOT, "kria", "data"))
    a = ap.parse_args()
    if a.size % 2:
        raise SystemExit("--size harus genap")
    os.makedirs(a.out, exist_ok=True)

    print("=" * 66)
    print(f" Data uji Kria - layer 0 Q16.16, {a.size}x{a.size}")
    print("=" * 66)
    net, P = load_yolo(a.yolo)
    w, b = P["L0"]
    w_q, b_q = to_q16(w, "L0.w"), to_q16(b, "L0.b")

    x = load_image(a.image, a.size)
    x_q = to_q16(x, "input")
    print("  Menghitung golden integer ...")
    g = conv_fixed(x_q, w_q, b_q, 3, 2)
    ref = torch_forward(net, x, 0)[0]

    err = np.abs(g / 65536.0 - ref)
    print(f"  Golden vs PyTorch: selisih maks {err.max():.2e}, rata-rata {err.mean():.2e}")

    cwd = os.getcwd()
    os.chdir(a.out)
    try:
        write_hex(w_q, "L0.w.hex")
        write_hex(b_q, "L0.b.hex")
        write_hex(LUT, "sigmoid_lut.hex")
        np.save("l0_input.npy", hwc(x_q).reshape(-1).astype(np.int32))
        np.save("l0_gold.npy", hwc(g).reshape(-1).astype(np.int32))
        np.save("l0_ref.npy", hwc(ref).astype(np.float32))
        print("  Tersimpan: l0_input.npy, l0_gold.npy, l0_ref.npy")
    finally:
        os.chdir(cwd)
    print(f"\nFolder: {a.out}")
    print(f"Lanjut di Vivado (Tcl Console): set IMG {a.size}; source kria/tambah_sumber.tcl")


if __name__ == "__main__":
    main()
