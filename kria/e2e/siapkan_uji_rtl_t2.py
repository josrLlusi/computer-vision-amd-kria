"""
siapkan_uji_rtl_t2.py - Data uji ModelSim per instruksi mesin tahap 2 (golden dari eksekutor prog_neck).

Untuk tiap instruksi terpilih, folder <out>/<nama>/ berisi:
  inst.hex   32 word instruksi
  blob.hex   blob CONV (beat 128 bit per baris; byte 0 = bit [7:0])
  act.hex    isi memori aktivasi TEPAT SEBELUM instruksi (word 128 bit)
  gold.hex   keluaran yang diharapkan (word 128 bit, mulai alamat base keluaran)
  info.txt   base_keluaran jumlah_word jumlah_beat_blob
Daftar folder ditulis ke <out>/daftar.txt.

Contoh (dari root repo):
  python kria/e2e/siapkan_uji_rtl_t2.py --out D:/kv_t2/rtl_conv
  python kria/e2e/siapkan_uji_rtl_t2.py --out D:/kv_t2/rtl_conv --semua      (semua CONV)
  python kria/e2e/siapkan_uji_rtl_t2.py --out D:/kv_t2/rtl_elt --semua --jenis ADD MAXPOOL5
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

PILIH = ["L6.cv1", "L6.m0.m0.cv1", "L7", "L9.cv2", "L10.m0.attn.pe", "L13.cv1", "L16.cv1", "L16.m0.cv1",
         "L16.m0.m0.cv1", "L16.cv2", "L20", "L22.m0.0.cv2", "L22.cv2"]


def baris128(words):
    """array (n, 16) byte -> baris hex 32 digit, byte 15 di kiri."""
    w = (np.asarray(words) & 0xFF).astype(np.uint8).reshape(-1, 16)
    return "\n".join("".join(f"{v:02x}" for v in row[::-1]) for row in w) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", default=os.path.join(R.ROOT, "assets", "gambar_tes.jpeg"))
    ap.add_argument("--kal", default=os.path.join(HERE, "data", "kal_neck_int8.pkl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--semua", action="store_true", help="semua instruksi dengan opcode di --jenis")
    ap.add_argument("--jenis", nargs="*", default=["CONV"], help="opcode untuk --semua (CONV ADD MAXPOOL5 ATTN)")
    ap.add_argument("--op", nargs="*", default=None, help="nama instruksi (bawaan: daftar PILIH)")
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

    nama = [o.get("nama") for o in P.seq]
    if a.semua:
        pcs = [i for i, o in enumerate(P.seq) if o["op"] in a.jenis]
    else:
        pcs = [nama.index(n) for n in (a.op or PILIH)]
    snap = {pc: None for pc in pcs}
    snap.update({pc + 1: None for pc in pcs})
    PN.eksekusi(P.img, PN.ddr_masukan(p3q, l5q), P.puncak, snap=snap)

    os.makedirs(a.out, exist_ok=True)
    daftar = []
    for pc in pcs:
        o = P.seq[pc]
        w = P.inst[pc]
        d = os.path.join(a.out, o["nama"].replace(".", "_"))
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "inst.hex"), "w") as f:
            f.write("\n".join(f"{v:08x}" for v in w) + "\n")
        base, n = w[1], P.words[o["out"]]
        with open(os.path.join(d, "act.hex"), "w") as f:
            f.write(baris128(snap[pc]))
        with open(os.path.join(d, "gold.hex"), "w") as f:
            f.write(baris128(snap[pc + 1][base:base + n]))
        nbeat = 0
        if o["op"] == "CONV":
            blob = np.frombuffer(P.img, dtype=np.uint8, count=w[18], offset=w[17])
            nbeat = len(blob) // 16
            with open(os.path.join(d, "blob.hex"), "w") as f:
                f.write(baris128(blob))
        with open(os.path.join(d, "info.txt"), "w") as f:
            f.write(f"{base} {n} {nbeat}\n")
        daftar.append(d.replace("\\", "/"))
        print(f"{pc:3d} {o['nama']:<22} keluaran @{base} {n} word, blob {nbeat} beat")
    with open(os.path.join(a.out, "daftar.txt"), "w") as f:
        f.write("\n".join(daftar) + "\n")
    with open(os.path.join(a.out, "puncak.txt"), "w") as f:
        f.write(f"{P.puncak}\n")


if __name__ == "__main__":
    main()
