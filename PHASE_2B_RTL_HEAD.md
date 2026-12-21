# Fase 2B — Verifikasi RTL Detection Head YOLO26n pretrained

21 Desember 2026 · Target Zybo Z7-10, xc7z010clg400-1 · Questa Altera Starter FPGA Edition 2025.2

**LULUS.** Seluruh 9.425 word ACT, 2.100 word BOX dan 100 baris keluaran RTL cocok persis dengan referensi integer [Fase 2A](PHASE_2A_PRETRAINED.md). Kedua deteksi mobil di atas ambang 0,25 berasal dari baris yang ditulis RTL.

![Deteksi dari keluaran RTL](phase_2b/rtl_160.png)

## Masukan dan cakupan

- Masukan adalah salinan berkas HEX dan metadata [golden 160](phase_2a/golden/160/) yang diverifikasi dengan manifest SHA-256. Gambar sumber berukuran 399×501 piksel. Feature map dari Neck pretrained pada L16/L19/L22 memiliki dimensi CHW 64×20×20, 128×10×10 dan 256×5×5.
- [tb_head.v](tb/tb_head.v) memuat memori langsung. RTL yang diuji mencakup yolo26_head_core, conv_engine, det_post, topk_sorter dan ram_tdp. Program berisi 24 layer cabang one-to-one. Header memuat nc=80, FB=5 dan 16 lane. K=100 diberikan saat elaborasi.
- Backbone dan Neck menggunakan hasil Python Fase 2A. Bridge [Fase 1C](PHASE_1C_BRIDGE_FIX.md), AXI, PS, DDR dan seluruh jaringan RTL tidak dijalankan. Uji ini membuktikan kesetaraan integer pada satu gambar. Akurasi COCO, operasi board dan timing fisik belum diuji.

## Pemeriksaan dan waktu

| Pemeriksaan | RTL dibanding golden | Selisih |
|---|---:|---:|
| ACT 128 bit | 9.425/9.425 | 0 |
| BOX 16 bit | 2.100/2.100 | 0 |
| Top-K, enam nilai per baris | 100/100 | 0 |

[Log Questa](phase_2b/simulation.log) mencatat CYCLES=1375049, ROWS=100, $finish pada 13.750.565 ns simulasi, 0 error dan 0 warning. Status keluar simulator 0. Waktu nyata **48,66 detik** diukur dengan /usr/bin/time untuk proses vsim termasuk elaborasi dan penulisan dump, tanpa kompilasi vlog dan pemeriksa Python. Counter Head menghitung **1.375.049 siklus**. Periode clock testbench 10 ns. Waktu simulasi tersebut bukan pengukuran kecepatan FPGA.

[Pemeriksa py/check.py](py/check.py) keluar 0 dan [mencatat PASS](phase_2b/check.log) tanpa opsi untuk melewati ACT atau BOX. Perbandingan dilakukan sebelum penyaringan confidence. Angka siklus berbeda dari baseline sintetis yang menggunakan K=300.

## Dekode RTL

[render.py](phase_2b/render.py) membaca [rows.txt](phase_2b/rows.txt), membagi empat koordinat dengan 4 dan skor dengan 65.535, lalu memetakan kotak letterbox ke gambar asli dengan mengurangi padding kiri 16 dan atas 0, membagi rasio 160/501 dan membatasi pada tepi gambar. Kelas berasal dari ID COCO. [Koordinat lengkap](phase_2b/detections.json).

| ID | Kelas | Confidence | x1 | y1 | x2 | y2 |
|---:|---|---:|---:|---:|---:|---:|
| 2 | car | 0,893446 | 20,35 | 151,87 | 380,45 | 372,62 |
| 2 | car | 0,500008 | 347,57 | 147,17 | 398,45 | 228,58 |

## Reproduksi tanpa menimpa data

Dari root proyek, gunakan Bash dengan Questa di PATH dan lisensi aktif. Simpan keluaran di direktori baru. Header program menentukan jumlah kelas. Default LAW=12 pada testbench tidak cukup untuk 4.608 word LUT, sehingga diperlukan LAW=13.

~~~bash
set -e
R=$PWD
D=$(mktemp -d)
cp phase_2a/golden/160/{*.hex,meta.json,rows_golden.txt} "$D/"
cd "$D"
vlib work
vlog -sv "$R"/rtl/{ram_tdp,topk_sorter,conv_engine,det_post,yolo26_head_core}.v "$R"/tb/tb_head.v
/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -k 5 600 vsim -c tb_head \
  -gLANES=16 -gLOGL=4 -gAAW=14 -gWAW=14 -gK=100 -gIW=7 -gOUTAW=10 \
  -gYXW=8 -gCW=7 -gPAW=11 -gPRW=8 -gLAW=13 -gBAW=12 \
  +actwords=9425 +boxwords=2100 +maxcyc=20000000 \
  -onfinish exit -do 'run -all; quit -f' > simulation.log 2>&1
grep -q 'Errors: 0, Warnings: 0' simulation.log
"$R/.venv/bin/python" -B "$R/py/check.py" .
~~~

Versi RTL dan testbench produksi tidak diubah. Syarat untuk melanjutkan ke [Fase 3A](PHASE_3A_LANE_OPTIMIZATION.md) terpenuhi.
