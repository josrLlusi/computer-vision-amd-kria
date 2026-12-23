# Uji end-to-end YOLO26n @320 di KV260

Gambar → kotak deteksi, memakai bitstream integrasi tahap 1 (backbone + head, tanpa build ulang):

```
gambar -> letterbox 320 -> int8 (PS)
       -> backbone L0-L5 INT8 (FPGA, 2 AXI DMA)            -> P3 40x40x128, L5 20x20x128 (int8)
       -> layer 6-22 numpy float32 (PS, neck_np.py)          -> P3/P4/P5 neck (float)
       -> int8 dengan skala masukan head (PS)
       -> head INT8 tim (FPGA, AXI-Lite 0xA000_0000)        -> 100 baris: kotak, skor, kelas
```

| File | Fungsi |
|---|---|
| `neck_np.py` | Layer 6-22 (C3k2/C3k, SPPF, C2PSA, upsample, concat) dalam numpy murni, untuk PS |
| `ekspor_neck.py` | Ekspor bobot layer 6-22 (BN dilebur) ke `data/neck_w.npz` + cek terhadap PyTorch |
| `rantai.py` | Model rantai di laptop: backbone integer (= bitstream), neck numpy, head golden tim (= RTL) |
| `uji_e2e.py` | Akurasi rantai vs YOLO26n float di coco128; membandingkan kalibrasi head |
| `siapkan_e2e.py` | Membuat paket board (bobot neck, program head, gambar uji, golden tiap tahap) |
| `uji_logit_kelas.py` | Simulasi presisi logit kelas head (int8/int16/klip/float) dan pemisahan sumber galat |
| `buat_notebook_e2e.py` | Membuat `uji_end_to_end.ipynb` untuk board |
| `uji_notebook_tiruan.py` | Menjalankan sel notebook di laptop dengan pynq ditiru (cek logika sebelum ke board) |

Urutan (dari root repo, venv aktif):

```
python kria/e2e/ekspor_neck.py
python kria/e2e/uji_e2e.py --dir D:/kv_data/coco128/images/train2017 --n-cal 32 --n-test 96 --pct 100 99.99
python kria/e2e/siapkan_e2e.py --head-kal kria/e2e/data/kal_head_feats.pkl --pct 99.99 --out D:/kv_e2e/board
python kria/e2e/buat_notebook_e2e.py D:/kv_e2e/board/uji_end_to_end.ipynb
python kria/e2e/uji_notebook_tiruan.py D:/kv_e2e/board
```

Catatan:
- Program head (prog/par/wgt/lut/sig) dimuat ke RAM head saat runtime, jadi kalibrasi head bisa diganti
  tanpa build ulang bitstream. Format dan RTL head tidak diubah.
- Backbone memakai kalibrasi yang tertanam di bitstream (`kalibrasi_asim_640_p99.99.npy`).
- Neck di PS memakai float32; di board hasilnya bisa beda +-1 di sedikit elemen masukan head dibanding
  laptop (urutan penjumlahan BLAS berbeda). Backbone tetap harus bit-exact.
- Acuan akurasi = YOLO26n float cabang **one2one** (`end2end=True`). Di ultralytics 8.4.x `predict()` bawaan memakai
  cabang one2many + NMS, yang bukan cabang head FPGA.
