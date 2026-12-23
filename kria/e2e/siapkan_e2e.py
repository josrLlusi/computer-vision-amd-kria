"""
siapkan_e2e.py - Paket board untuk uji end-to-end YOLO26n @320 di KV260 (bitstream tahap 1, tanpa build ulang).

Isi folder --out (unggah semuanya ke satu folder di Jupyter, misalnya yolo26_test/e2e/):
  neck_np.py, neck_w.npz        layer 6-22 di PS (numpy)
  head/*.hex, head/meta.json    program head (dimuat saat runtime ke RAM head)
  e2e_data.npz                  gambar uji (letterbox 320) + golden laptop tiap tahap:
                                  in_words  masukan DMA backbone
                                  p3_words, l5_words  keluaran backbone (harus bit-exact)
                                  act_words masukan head dari laptop (neck float: boleh beda +-1 di sedikit elemen)
                                  rows      100 baris head dari laptop
  kelas.json                    80 nama kelas COCO
  uji_end_to_end.ipynb          notebook (dibuat buat_notebook_e2e.py)

Contoh (dari root repo):
  python kria/e2e/siapkan_e2e.py --head-kal kria/e2e/data/kal_head_feats.pkl --out D:/kv_e2e/board
"""
import argparse
import json
import os
import pickle
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rantai as R  # noqa: E402

COCO = "D:/kv_data/coco128/images/train2017"
GAMBAR = [os.path.join(R.ROOT, "assets", "gambar_tes.jpeg")] + [
    os.path.join(COCO, f) for f in ("000000000036.jpg", "000000000042.jpg", "000000000049.jpg",
                                    "000000000061.jpg", "000000000071.jpg", "000000000074.jpg")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--head-kal", default=None,
                    help="fitur kalibrasi head (.pkl dari uji_e2e.py); tanpa opsi = kalibrasi asli tim")
    ap.add_argument("--pct", type=float, default=100.0)
    ap.add_argument("--out", default="D:/kv_e2e/board")
    ap.add_argument("--gambar", nargs="*", default=GAMBAR)
    a = ap.parse_args()

    import cv2
    import golden as g

    kal = None
    if a.head_kal:
        with open(a.head_kal, "rb") as f:
            kal = pickle.load(f)
    ch = R.Rantai(kal)
    if kal is not None:
        ch.hd = R.Head(kal, a.pct)
    hd = ch.hd
    os.makedirs(os.path.join(a.out, "head"), exist_ok=True)
    meta = g.write_files(hd.P, os.path.join(a.out, "head"))
    with open(os.path.join(a.out, "head", "kalibrasi.json"), "w") as f:
        json.dump(dict(kal="ulang" if kal else "tim", pct=a.pct, n_gambar=len(kal) if kal else 1,
                       s_in=[float(s) for s in hd.s_in], s_cls=float(hd.st["s_cls"])), f, indent=1)
    shutil.copy(os.path.join(HERE, "neck_np.py"), a.out)
    shutil.copy(os.path.join(HERE, "data", "neck_w.npz"), a.out)
    with open(os.path.join(a.out, "kelas.json"), "w") as f:
        json.dump([hd.names[i] for i in range(hd.nc)], f)

    D = {k: [] for k in ("nama", "rgb", "lb", "in_words", "p3_words", "l5_words", "act_words", "rows")}
    for fn in a.gambar:
        bgr = cv2.imread(fn)
        rgb, r, left, top = R.letterbox(bgr)
        out = ch.jalan(rgb)
        D["nama"].append(os.path.basename(fn))
        D["rgb"].append(rgb)
        D["lb"].append([r, left, top, bgr.shape[0], bgr.shape[1]])
        D["in_words"].append(R.input_words(rgb))
        D["p3_words"].append(R.to_words(out["p3q"]))
        D["l5_words"].append(R.to_words(out["l5q"]))
        D["act_words"].append(hd.act_words(out["fq"]))
        D["rows"].append(out["rows"])
        det = R.baris_ke_deteksi(out["rows"], r, left, top, bgr.shape[:2])
        print(f"  {os.path.basename(fn):<20} {len(det)} deteksi: "
              + ", ".join(f"{hd.names[int(d[5])]} {d[4]:.2f}" for d in det))
    np.savez_compressed(
        os.path.join(a.out, "e2e_data.npz"),
        nama=np.array(D["nama"]), rgb=np.stack(D["rgb"]), lb=np.array(D["lb"], dtype=np.float64),
        in_words=np.stack(D["in_words"]), p3_words=np.stack(D["p3_words"]), l5_words=np.stack(D["l5_words"]),
        act_words=np.stack(D["act_words"]), rows=np.stack(D["rows"]),
        s_p3=np.float64(ch.bb.s3), z_p3=np.int64(ch.bb.z3), s_l5=np.float64(ch.bb.s5), z_l5=np.int64(ch.bb.z5),
        s_in=np.array(hd.s_in, dtype=np.float64), in_base=np.array(hd.P.in_base),
        n_input_words=np.int64(hd.P.n_input_words), kal=np.array("ulang" if kal else "tim"))
    print(f"Head: {meta['n_prog']} prog, {meta['n_wgt']} wgt, {meta['n_par']} par, s_in {np.round(hd.s_in, 5)}")
    print(f"Folder: {a.out}")


if __name__ == "__main__":
    main()
