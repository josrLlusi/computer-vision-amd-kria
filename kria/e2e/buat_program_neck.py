"""
buat_program_neck.py - Program mesin tahap 2 (layer 6-22 INT8) untuk satu gambar + data uji RTL.

Langkah: backbone INT8 (bit-exact bitstream) -> neck_int8 (kalibrasi tetap dari uji_neck_int8.py) ->
prog_neck.rakit -> eksekutor acuan dari image terenkode (harus bit-exact) -> tulis file.

Keluaran (--out):
  neck_img.bin / neck_img.hex   image DDR mesin (program, par, LUT, bobot); .hex = word 32 bit
  ddr_l4.hex, ddr_l5.hex        masukan (keluaran backbone, HWC int8), word 32 bit
  head_in_gold.hex              keluaran yang diharapkan = RAM aktivasi masukan head (11200 word x 128 bit)
  gold_ops.npz                  keluaran tiap instruksi (untuk debug RTL per operasi)
  program.txt                   listing instruksi + ringkasan

Contoh (dari root repo):
  python kria/e2e/buat_program_neck.py --image assets/gambar_tes.jpeg --out D:/kv_t2/uji
"""
import argparse
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rantai as R  # noqa: E402
import neck_int8 as NI  # noqa: E402
import prog_neck as PN  # noqa: E402


def hex32(b, fn):
    a = np.frombuffer(bytes(b) + bytes(-len(b) % 4), dtype=np.uint32)
    with open(fn, "w") as f:
        f.write("\n".join(f"{v:08x}" for v in a) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", default=os.path.join(R.ROOT, "assets", "gambar_tes.jpeg"))
    ap.add_argument("--kal", default=os.path.join(HERE, "data", "kal_neck_int8.pkl"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import cv2
    import torch
    from ultralytics import YOLO

    ch = R.Rantai()
    net = YOLO(R.PT).model
    net.fuse()
    net.eval()
    cap = {}
    for i in (4, 5):
        net.model[i].register_forward_hook(lambda m, inp, o, i=i: cap.__setitem__(i, o[0].double().numpy()))
    with open(a.kal, "rb") as f:
        kv = pickle.load(f)
    N = NI.NeckInt8(net, ch.hd.s_in, NI.Kal("apply", kv["vals"]))
    rgb, *_ = R.letterbox(cv2.imread(a.image))
    with torch.no_grad():
        net(torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float()[None] / 255.0)
    p3q, l5q = ch.bb.jalan(R.input_q(rgb))
    r = N.jalan(cap[4], cap[5], p3q, ch.bb.s3, ch.bb.z3, l5q, ch.bb.s5, ch.bb.z5)
    P = PN.rakit(r)

    ddr = PN.ddr_masukan(p3q, l5q)
    jejak = {}
    PN.eksekusi(P.img, ddr, P.puncak, jejak)
    beda = [P.seq[pc]["nama"] for pc in jejak if not np.array_equal(jejak[pc], P.seq[pc]["gold"])]
    gold = PN.gambar_head(r["p3"], r["p4"], r["p5"])
    assert not beda and bytes(ddr[PN.REG_HEAD]) == gold, beda

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "neck_img.bin"), "wb") as f:
        f.write(P.img)
    hex32(P.img, os.path.join(a.out, "neck_img.hex"))
    hex32(ddr[PN.REG_L4], os.path.join(a.out, "ddr_l4.hex"))
    hex32(ddr[PN.REG_L5], os.path.join(a.out, "ddr_l5.hex"))
    g = np.frombuffer(gold, dtype=np.uint8).reshape(-1, 16)
    with open(os.path.join(a.out, "head_in_gold.hex"), "w") as f:
        f.write("\n".join("".join(f"{v:02x}" for v in row[::-1]) for row in g) + "\n")
    np.savez_compressed(os.path.join(a.out, "gold_ops.npz"),
                        **{f"{pc:03d}": jejak[pc].astype(np.int8) for pc in jejak})
    ring = PN.ringkas(P)
    with open(os.path.join(a.out, "program.txt"), "w", encoding="utf-8") as f:
        f.write(ring + "\n\n" + PN.daftar(P) + "\n")
    print(ring)
    print(f"eksekutor dari image terenkode: {len(jejak)}/{len(jejak)} operasi bit-exact, image masukan head sama")
    print(f"file ditulis ke {a.out}")


if __name__ == "__main__":
    main()
