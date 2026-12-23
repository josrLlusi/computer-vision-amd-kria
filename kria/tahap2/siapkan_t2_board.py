"""
siapkan_t2_board.py - Paket board untuk uji YOLO26n @320 MURNI FPGA (bitstream tahap 1 + mesin tahap 2):
gambar -> backbone L0-L5 (PL) -> mesin tahap 2 L6-22 (PL) -> head (PL) -> kotak deteksi. PS hanya pra-proses,
memindahkan buffer, dan menggambar kotak.

Isi folder --out (unggah semuanya ke satu folder di Jupyter):
  neck_img.bin              image DDR mesin tahap 2 (program + bobot + par + LUT), sama untuk semua gambar
  head/*.hex                program head tim (kalibrasi asli tim = skala keluaran mesin tahap 2)
  kelas.json                80 nama kelas COCO
  t2_data.npz               gambar uji (letterbox 320) + golden laptop tiap tahap (semua harus bit-exact):
                              in_words   masukan DMA backbone
                              p3_words, l5_words   keluaran backbone
                              head_words image masukan head (keluaran STORE mesin tahap 2, 11200 x 128 bit)
                              rows       100 baris head
  uji_murni_fpga.ipynb      notebook (dibuat buat_notebook_t2.py)

Contoh (dari root repo):
  python kria/tahap2/siapkan_t2_board.py --out D:/kv_t2/board
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E2E = os.path.join(os.path.dirname(HERE), "e2e")
sys.path.insert(0, E2E)
import rantai as R  # noqa: E402
import neck_int8 as NI  # noqa: E402
import prog_neck as PN  # noqa: E402

COCO = "D:/kv_data/coco128/images/train2017"
GAMBAR = [os.path.join(R.ROOT, "assets", "gambar_tes.jpeg")] + [
    os.path.join(COCO, f) for f in ("000000000036.jpg", "000000000042.jpg", "000000000049.jpg",
                                    "000000000061.jpg", "000000000071.jpg", "000000000074.jpg")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kal", default=os.path.join(E2E, "data", "kal_neck_int8.pkl"))
    ap.add_argument("--out", default="D:/kv_t2/board")
    ap.add_argument("--gambar", nargs="*", default=GAMBAR)
    a = ap.parse_args()

    import cv2
    import torch
    from ultralytics import YOLO
    import golden as g

    ch = R.Rantai()                      # head kalibrasi asli tim
    hd = ch.hd
    net = YOLO(R.PT).model
    net.fuse()
    net.eval()
    cap = {}
    for i in (4, 5):
        net.model[i].register_forward_hook(lambda m, inp, o, i=i: cap.__setitem__(i, o[0].double().numpy()))
    with open(a.kal, "rb") as f:
        kv = pickle.load(f)
    N = NI.NeckInt8(net, hd.s_in, NI.Kal("apply", kv["vals"]))

    os.makedirs(os.path.join(a.out, "head"), exist_ok=True)
    meta = g.write_files(hd.P, os.path.join(a.out, "head"))
    with open(os.path.join(a.out, "kelas.json"), "w") as f:
        json.dump([hd.names[i] for i in range(hd.nc)], f)

    D = {k: [] for k in ("nama", "rgb", "lb", "in_words", "p3_words", "l5_words", "head_words", "rows")}
    img = None
    for fn in a.gambar:
        bgr = cv2.imread(fn)
        rgb, r, left, top = R.letterbox(bgr)
        with torch.no_grad():
            net(torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float()[None] / 255.0)
        p3q, l5q = ch.bb.jalan(R.input_q(rgb))
        res = N.jalan(cap[4], cap[5], p3q, ch.bb.s3, ch.bb.z3, l5q, ch.bb.s5, ch.bb.z5)
        P = PN.rakit(res)
        if img is None:
            img, puncak, ninst = P.img, P.puncak, len(P.inst)
        assert P.img == img, "image program berubah antar gambar (seharusnya hanya bergantung kalibrasi)"
        # eksekutor dari image terenkode harus sama dengan model integer
        ddr = PN.ddr_masukan(p3q, l5q)
        PN.eksekusi(img, ddr, puncak)
        gold = PN.gambar_head(res["p3"], res["p4"], res["p5"])
        assert bytes(ddr[PN.REG_HEAD]) == gold
        fq = [np.asarray(res[k]).astype(np.int64) for k in ("p3", "p4", "p5")]
        hw = np.frombuffer(gold, dtype=np.uint32).copy()
        assert np.array_equal(hw, hd.act_words(fq)), "format image head beda dengan RAM aktivasi head"
        rows = hd.jalan(fq)
        D["nama"].append(os.path.basename(fn))
        D["rgb"].append(rgb)
        D["lb"].append([r, left, top, bgr.shape[0], bgr.shape[1]])
        D["in_words"].append(R.input_words(rgb))
        D["p3_words"].append(R.to_words(p3q))
        D["l5_words"].append(R.to_words(l5q))
        D["head_words"].append(hw)
        D["rows"].append(rows)
        det = R.baris_ke_deteksi(rows, r, left, top, bgr.shape[:2])
        print(f"  {os.path.basename(fn):<20} {len(det)} deteksi: "
              + ", ".join(f"{hd.names[int(d[5])]} {d[4]:.2f}" for d in det))

    with open(os.path.join(a.out, "neck_img.bin"), "wb") as f:
        f.write(img)
    np.savez_compressed(
        os.path.join(a.out, "t2_data.npz"),
        nama=np.array(D["nama"]), rgb=np.stack(D["rgb"]), lb=np.array(D["lb"], dtype=np.float64),
        in_words=np.stack(D["in_words"]), p3_words=np.stack(D["p3_words"]), l5_words=np.stack(D["l5_words"]),
        head_words=np.stack(D["head_words"]), rows=np.stack(D["rows"]),
        puncak=np.int64(puncak), n_inst=np.int64(ninst))
    print(f"image mesin {len(img)} byte, {ninst} instruksi, puncak memori {puncak} word")
    print(f"Head: {meta['n_prog']} prog, {meta['n_wgt']} wgt, {meta['n_par']} par, s_in {np.round(hd.s_in, 5)}")
    print(f"Folder: {a.out}")


if __name__ == "__main__":
    main()
