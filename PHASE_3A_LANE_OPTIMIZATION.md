# Fase 3A — Evaluasi 8 dan 4 lane untuk YOLO26n Head

21 Desember 2026 · Digilent Zybo Z7-10 · xc7z010clg400-1

**Semua konfigurasi lulus secara bit-exact pada input pretrained 160×160.** Gunakan **LANES=4, LOGL=2** sebagai kandidat pertama untuk evaluasi Zybo. Empat lane memiliki jumlah jalur MAC paralel paling sedikit dan antarmuka word ACT/WGT 32 bit yang seukuran dengan word host. Biayanya 3,584 kali jumlah siklus 16 lane. Kelayakan fisik belum terbukti. Seluruh konfigurasi masih membutuhkan perubahan penyimpanan agar muat di target.

## Dasar perbandingan

[Fase 2B](PHASE_2B_RTL_HEAD.md) lulus sebelum eksperimen lane dimulai. Golden 16 lane dipakai langsung. Untuk 8 dan 4 lane, [prepare.py](phase_3a/prepare.py) memeriksa SHA-256 checkpoint lokal dan mengambil bobot cabang one-to-one melalui UltraHead. Masukan P3/P4/P5 dan statistik kuantisasi berasal dari [Fase 2A](phase_2a/golden/160/). Tidak ada inferensi ulang Backbone, kalibrasi baru atau unduhan. Parameter tetap nc=80, K=100, FB=5, 24 layer, INT8 dan box INT16.

Setiap konfigurasi dijalankan satu kali secara berurutan di Questa Altera Starter FPGA Edition 2025.2 menggunakan library RTL yang sama. Pengukuran waktu proses vsim mencakup elaborasi dan penulisan dump, tanpa kompilasi dan pemeriksaan Python. Nilainya bergantung pada laptop dan simulator.

| LANES | LOGL | ACT cocok | BOX cocok | Baris cocok | Siklus Head | Rasio siklus | Waktu nyata | Exit vsim / checker |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 16 | 4 | 9.425/9.425 | 2.100/2.100 | 100/100 | 1.375.049 | 1,000× | 48,66 s | 0 / 0 |
| 8 | 3 | 18.850/18.850 | 2.100/2.100 | 100/100 | 2.559.624 | 1,861× | 60,52 s | 0 / 0 |
| 4 | 2 | 37.700/37.700 | 2.100/2.100 | 100/100 | 4.928.774 | 3,584× | 74,86 s | 0 / 0 |

Semua log mencapai $finish dengan 0 error dan 0 warning. Setiap hasil dibandingkan dengan golden sendiri memakai py/check.py, termasuk seluruh RAM yang terpakai dan 100 baris sebelum ambang confidence. [Pemeriksa lintas lane](phase_3a/compare.py) juga menyamakan susunan byte ACT, data BOX, parameter, LUT, instruksi setelah normalisasi alamat, bobot termasuk depthwise, serta 600 nilai keluaran terhadap acuan Fase 2A. Tidak ada mismatch.

| Lane | Konfigurasi | Log | Hasil pemeriksa | Keluaran RTL |
|---|---|---|---|---|
| 16 | [meta](phase_2b/meta.json) | [vsim](phase_2b/simulation.log) | [PASS](phase_2b/check.log) | [rows](phase_2b/rows.txt) |
| 8 | [meta](phase_3a/L8/meta.json) | [vsim](phase_3a/L8/simulation.log) | [PASS](phase_3a/L8/check.log) | [rows](phase_3a/L8/rows.txt) |
| 4 | [meta](phase_3a/L4/meta.json) | [vsim](phase_3a/L4/simulation.log) | [PASS](phase_3a/L4/check.log) | [rows](phase_3a/L4/rows.txt) |

SHA-256 ketiga rows.txt identik, `e78b9fa7290884649c55a045ad08ba7571acbd248cfaa88e6526ef4a0612452f`. [Gambar RTL](phase_2b/rtl_160.png) berlaku untuk ketiganya. Dua mobil melewati confidence 0,25 dengan skor 0,893446 dan 0,500008.

## Packing, program dan pengalamatan

py/quantize.py membangun program dengan jumlah lane yang dipilih. py/golden.py mengemas channel berurutan dari byte rendah, menghitung ulang jumlah chunk per piksel, alamat tensor sementara, offset bobot dan deskriptor. Bobot depthwise dikelompokkan menurut chunk, posisi kernel dan lane. Memecah setiap baris HEX lama tanpa mengubah deskriptor dan tata letak depthwise berisiko salah. Tidak diperlukan perubahan RTL.

| Lane | Bit per word ACT/WGT | Base P3/P4/P5 internal | Input ACT word | Total ACT word | WGT word | AAW | WAW |
|---:|---:|---|---:|---:|---:|---:|---:|
| 16 | 128 | 0 / 1600 / 2400 | 2800 | 9425 | 9503 | 14 | 14 |
| 8 | 64 | 0 / 3200 / 4800 | 5600 | 18850 | 19006 | 15 | 15 |
| 4 | 32 | 0 / 6400 / 9600 | 11200 | 37700 | 38012 | 16 | 16 |

AAW dan WAW dihitung dari kedalaman masing-masing, dibulatkan ke atas dalam log2. Untuk ketiga konfigurasi, base host ekuivalen 32 bit adalah 0/6400/9600. Uji ini memuat RAM langsung. Lebar jalur host dan handshake AXI untuk 4/8 lane belum diuji. Parameter lain tetap IW=7, OUTAW=10, YXW=8, CW=7, PAW=11, PRW=8, LAW=13 dan BAW=12.

## Memori logis dan keputusan Zybo

| Memori | Data yang diperlukan, byte | Kapasitas array tb_head, byte |
|---|---:|---:|
| ACT termasuk input dan workspace | 150.800 | 262.144 |
| WGT | 152.048 | 262.144 |
| PROG, 224 × 4 | 896 | 1.024 |
| PAR, 1.516 × 8 | 12.128 | 16.384 |
| LUT, 4.608 × 4 | 18.432 | 32.768 |
| SIG, 256 × 4 | 1.024 | 1.024 |
| BOX, 2.100 × 2 | 4.200 | 8.192 |
| OUT, 100 × 6 × 4 | 2.400 | 4.096 |
| **Total** | **341.928** | **587.776** |

Ketiga konfigurasi berbagi angka byte yang sama karena channel masukan dan aktivasi yang dipaketkan habis dibagi 16, 8 dan 4. Input 44.800 byte sudah termasuk ACT. Kolom terakhir berasal dari depth bawaan 2 pangkat lebar alamat yang diteruskan oleh tb_head.v. Ini hanya ukuran array logis, tidak mencakup sorter, register, FIFO, packing BRAM, port atau buffer tambahan.

Mengacu pada kapasitas nominal 270 KiB (276.480 byte) dalam [audit](CODEX_AUDIT.md), ACT dan WGT saja membutuhkan 302.848 byte. Bahkan total data minimum di tabel melebihi kapasitas itu sebesar 65.448 byte bila disimpan serentak di BRAM. Mengurangi lane mempersempit word tetapi memperdalam RAM. Tidak ada penghematan byte untuk model ini.

Untuk prioritas fungsi, kandidat 4 lane memberi lebar word paling sederhana dan paralelisme terendah. Kandidat 8 lane memerlukan sekitar 48% lebih sedikit siklus daripada 4 lane dan layak dibandingkan bila pemetaan memori dan logika memungkinkan. Sebelum implementasi fisik, pertimbangkan depth sesuai kebutuhan, pemuatan bobot per layer dari DDR3 dan buffer lokal, serta ganti target UltraRAM untuk ACT. Tidak ada klaim utilisasi LUT, FF, DSP, BRAM fisik, frekuensi atau FPS. Semua memerlukan verifikasi oleh rekan menggunakan Vivado. Fase ini tidak mengubah wrapper Kria, arsitektur atau RTL produksi.

## Reproduksi

Dari root proyek, periksa hasil yang sudah ada tanpa simulasi ulang:

~~~bash
.venv/bin/python -B phase_3a/compare.py
~~~

Untuk regenerasi di lokasi baru, gunakan perintah berikut. Kompilasi satu kali di direktori kerja baru seperti pada Fase 2B. Contoh ini menggunakan library bersama, batas waktu per proses 600 detik dan pemeriksa untuk masing-masing konfigurasi lane.

~~~bash
set -e
R=$PWD
D=$(mktemp -d)
.venv/bin/python -B phase_3a/prepare.py "$D"
cd "$D"
vlib work
vlog -sv "$R"/rtl/{ram_tdp,topk_sorter,conv_engine,det_post,yolo26_head_core}.v "$R"/tb/tb_head.v
for spec in 8:3:15:18850 4:2:16:37700; do
    IFS=: read -r lanes logl aw act <<< "$spec"
    cd "$D/L$lanes"
    /usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -k 5 600 vsim -c -lib "$D/work" tb_head \
      -gLANES="$lanes" -gLOGL="$logl" -gAAW="$aw" -gWAW="$aw" -gK=100 \
      -gIW=7 -gOUTAW=10 -gYXW=8 -gCW=7 -gPAW=11 -gPRW=8 -gLAW=13 -gBAW=12 \
      +actwords="$act" +boxwords=2100 +maxcyc=20000000 \
      -onfinish exit -do 'run -all; quit -f' >simulation.log 2>&1
    grep -q 'Errors: 0, Warnings: 0' simulation.log
    "$R/.venv/bin/python" -B "$R/py/check.py" . >check.log
    cat check.log
done
~~~

Batas pengujian tetap satu gambar dan satu resolusi, dengan fitur pretrained dari Python. Belum ada verifikasi sistem penuh pada board. Fase 3A selesai.
