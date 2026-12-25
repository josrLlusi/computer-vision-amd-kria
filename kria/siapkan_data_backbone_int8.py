"""
siapkan_data_backbone_int8.py - Data untuk uji backbone YOLO26n L0-L5 INT8 di Kria KV260

Menghasilkan di kria/data_bb_i8/:
  Untuk Vivado (dibaca saat sintesis):
    L0i8.*, L1i8.*, L2i8.*.*, L3i8.*, L4i8.*.*, L5i8.*   (72 file .hex, termasuk *.pad.hex = zero point masukan)
  Untuk board (diunggah ke Jupyter bersama .bit dan .hwh):
    bb_input.npy   uint32 [H*W]            1 word per piksel: R | G<<8 | B<<16 (int8)
    bb_gold_p3.npy uint32 [H/8*W/8*32]     keluaran layer 4 (P3) yang diharapkan, bit-exact
    bb_gold_l5.npy uint32 [H/16*W/16*32]   keluaran layer 5 yang diharapkan, bit-exact
    bb_ref.npz     ref_p3, ref_l5 (PyTorch float, HWC), s_p3, s_l5, z_p3, z_l5 (float = (int8 - z) * s)

Contoh (dari root repo):
  python kria/siapkan_data_backbone_int8.py --size 640
Ukuran --size harus sama dengan IMG saat build Vivado.
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "int8"))
from ekstrak_uji_int8 import chain_build, hwc, pakai_kalibrasi, write_hex, write_params  # noqa: E402


def to_words(a):
    """int8 HWC -> uint32, 4 saluran per word, saluran rendah di byte rendah."""
    b = np.ascontiguousarray(hwc(a).astype(np.int8))
    return b.reshape(-1).view(np.uint32).copy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yolo", default=os.path.join(ROOT, "yolo26n.pt"))
    ap.add_argument("--image", default=os.path.join(ROOT, "assets", "gambar_tes.jpeg"))
    ap.add_argument("--size", type=int, default=640, help="lebar = tinggi citra (kelipatan 16)")
    ap.add_argument("--out", default=os.path.join(ROOT, "kria", "data_bb_i8"))
    ap.add_argument("--calib-file", default=None,
                    help="rentang kalibrasi tetap (.npy dari uji_kalibrasi_int8.py --simpan); "
                         "tanpa opsi ini rentang diambil dari --image sendiri")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    print("=" * 66)
    print(f" Data uji Kria - backbone L0-L5 INT8, {a.size}x{a.size}")
    print("=" * 66)
    if a.calib_file:
        pakai_kalibrasi(np.load(a.calib_file).tolist())
        print(f"  Kalibrasi tetap: {a.calib_file}")
    r = chain_build(a.yolo, a.image, a.size)
    pakai_kalibrasi(None)
    print("  layer  bentuk            INT8 vs PyTorch (relatif)")
    for i, shp, _, rel in r["stats"]:
        print(f"  L{i}     {str(tuple(shp)):<17} {rel:.2e}")

    cwd = os.getcwd()
    os.chdir(a.out)
    try:
        for stem, P in r["files"].items():
            write_params(P, stem, quiet=True)
        print(f"  Tersimpan: {len(r['files']) * 6} file bobot L0i8 .. L5i8")
        x = hwc(r["x_q"]).astype(np.int8)
        words = (x[..., 0].astype(np.uint8).astype(np.uint32)
                 | (x[..., 1].astype(np.uint8).astype(np.uint32) << 8)
                 | (x[..., 2].astype(np.uint8).astype(np.uint32) << 16)).reshape(-1)
        np.save("bb_input.npy", words)
        p3, s3, ref3, z3 = r["p3"]
        l5, s5, ref5, z5 = r["l5"]
        np.save("bb_gold_p3.npy", to_words(p3))
        np.save("bb_gold_l5.npy", to_words(l5))
        np.savez("bb_ref.npz", ref_p3=hwc(ref3).astype(np.float32), ref_l5=hwc(ref5).astype(np.float32),
                 s_p3=np.float64(s3), s_l5=np.float64(s5), z_p3=np.int64(z3), z_l5=np.int64(z5))
        # salinan hex untuk simulasi (format sama dengan --mode chain)
        write_hex(hwc(r["x_q"]), "i8_input.hex", 2, quiet=True)
        write_hex(hwc(p3), "i8_gold.hex", 2, quiet=True)
        write_hex(hwc(l5), "i8_gold2.hex", 2, quiet=True)
        print("  Tersimpan: bb_input.npy, bb_gold_p3.npy, bb_gold_l5.npy, bb_ref.npz")
    finally:
        os.chdir(cwd)
    print(f"\nFolder: {a.out}")
    print(f"Lanjut di Vivado (Tcl Console): set IMG {a.size}; source kria/tambah_sumber_backbone_int8.tcl")


if __name__ == "__main__":
    main()
