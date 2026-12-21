# Fase 2A — Referensi pretrained YOLO26n di CPU

21 Desember 2026 · Target Digilent Zybo Z7-10 · Sumber proyek c3d7ae8 beserta perubahan lokal

**Referensi Python dan vektor Head siap untuk simulasi berikutnya.** Pada gambar ini dua mobil utama terdeteksi di ketiga resolusi oleh model FP32 maupun Head INT8. Mulai pengujian Head dengan 160×160 karena kebutuhan ACT seperempat dari 320×320. Gunakan 320×320 untuk menguji perbedaan deteksi lemah setelah kuantisasi. Belum ada simulasi RTL pretrained atau pengukuran FPGA pada fase ini.

## Asal data dan lingkungan

- [Dokumentasi Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/) dan [checkpoint resmi YOLO26n deteksi](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt). [Metadata rilis](phase_2a/source.json) mencatat ID 340096055 dan 5.544.453 byte. SHA-256 lokal cocok dengan digest GitHub sebelum model dibuka.
- [Checkpoint lokal](phase_2a/yolo26n.pt) — `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`.
- [Gambar asli](assets/gambar_tes.jpeg), lebar 399, tinggi 501 — `4cd8f5334084559779424dd7223a32019ea6643d5227a84011288cc13a07d408`.
- Python 3.10.12 di .venv proyek. Awalnya hanya NumPy 2.2.6, pip 26.3 dan setuptools 59.6.0. Setelah persetujuan, dipasang PyTorch 2.8.0+cpu, torchvision 0.23.0+cpu, Ultralytics 8.4.20, OpenCV 4.12.0.88, Pillow 12.3.0 dan dependensi. [Daftar versi lengkap](phase_2a/golden/requirements.txt) dan [konfigurasi, kelas serta hash sumber](phase_2a/golden/run.json). pip check lulus.
- Wheel nvidia-ml-py sempat diunduh karena metadata Ultralytics 8.4.251 memintanya pada Linux. Wheel ini tidak dipasang. Versi 8.4.20 mendukung checkpoint dan tidak mewajibkan paket tersebut. Tidak ada paket NVIDIA, CUDA atau Triton di lingkungan akhir. Kedua wheel CPU digunakan ulang dan lolos uji integritas ZIP.

| Wheel Linux x86_64 cp310 | SHA-256 |
|---|---|
| torch 2.8.0+cpu | 16d75fa4e96ea28a785dfd66083ca55eb1058b6d6c5413f01656ca965ee2077e |
| torchvision 0.23.0+cpu | bc6cee94bcc145d59426fd5289ca91e42cdb60e9886590f29d88f9f03c6bdea3 |

Pemeriksaan runtime memberi torch.version.cuda=None, torch.backends.cuda.is_built()=False, torch.cuda.is_available()=False dan torchvision.extension._check_cuda_version()=-1. Seluruh inferensi memakai CPU, dua thread PyTorch dan satu thread OpenCV.

## Metode dan hasil deteksi

Skrip scripts/inferensi_dasar.py menjalankan predict satu gambar, sedangkan py/run_image.py menyediakan jalur Head sintetis atau nyata. [Generator Fase 2A](phase_2a/reference.py) memanfaatkan py/ultra_adapter.py untuk model eval, letterbox persegi auto=False, RGB dibagi 255, bentuk NCHW, dan hook sebelum Detect. Hook keluaran mengambil prediksi resmi dari forward yang sama. Model memiliki 80 kelas COCO, end2end aktif, reg_max=1 dan cabang one2one_cv2/one2one_cv3. Tidak ada NMS tambahan.

Confidence harus lebih besar dari 0,25. Kotak xyxy dalam piksel gambar asli, setelah mengurangi padding, membagi rasio dan membatasi koordinat ke tepi gambar. x2=399 adalah batas kanan kontinu. Prediksi FP32 mentah memiliki bentuk 300×6 per resolusi. Untuk golden Head dipilih K=100 mengikuti top proyek. Semua hasil di atas ambang dari Head float hasil rekonstruksi cocok dengan model resmi dalam toleransi absolut 0,002 dan relatif 0,00001.

| Resolusi | Rasio | Padding kiri/atas | Deteksi FP32 | Deteksi Head INT8 | Data lengkap |
|---|---:|---:|---|---|---|
| 160 | 0,319361 | 16/0 | [2 mobil](phase_2a/golden/160/fp32.png) | [2 mobil](phase_2a/golden/160/int8.png) | [JSON](phase_2a/golden/160/detections.json) |
| 320 | 0,638723 | 32/0 | [3 mobil](phase_2a/golden/320/fp32.png) | [2 mobil](phase_2a/golden/320/int8.png) | [JSON](phase_2a/golden/320/detections.json) |
| 640 | 1,277445 | 65/0 | [2 mobil](phase_2a/golden/640/fp32.png) | [2 mobil](phase_2a/golden/640/int8.png) | [JSON](phase_2a/golden/640/detections.json) |

| Input | Jalur | Kelas COCO | Confidence | x1 | y1 | x2 | y2 |
|---|---|---|---:|---:|---:|---:|---:|
| 160 | FP32 | 2 car | 0.888561 | 18.22 | 153.34 | 376.64 | 374.11 |
| 160 | FP32 | 2 car | 0.488199 | 349.89 | 148.46 | 399.00 | 228.37 |
| 160 | INT8 | 2 car | 0.893446 | 20.35 | 151.87 | 380.45 | 372.62 |
| 160 | INT8 | 2 car | 0.500008 | 347.57 | 147.17 | 398.45 | 228.58 |
| 320 | FP32 | 2 car | 0.943268 | 18.53 | 155.99 | 382.21 | 371.98 |
| 320 | FP32 | 2 car | 0.723319 | 353.85 | 150.97 | 399.00 | 230.92 |
| 320 | FP32 | 2 car | 0.337349 | 1.14 | 374.07 | 37.00 | 500.42 |
| 320 | INT8 | 2 car | 0.941863 | 18.79 | 155.00 | 380.45 | 372.62 |
| 320 | INT8 | 2 car | 0.716747 | 353.83 | 151.08 | 399.00 | 230.93 |
| 640 | FP32 | 2 car | 0.947013 | 17.94 | 156.24 | 381.33 | 372.41 |
| 640 | FP32 | 2 car | 0.719303 | 353.23 | 150.92 | 399.00 | 231.02 |
| 640 | INT8 | 2 car | 0.878187 | 18.00 | 157.35 | 378.88 | 372.62 |
| 640 | INT8 | 2 car | 0.728634 | 353.05 | 150.69 | 399.00 | 230.54 |

Pada 320, kotak ketiga berada di tepi kiri bawah dan tidak muncul di atas ambang pada INT8. Gambar tidak memiliki anotasi ground truth. Jumlah deteksi dan skor satu gambar tidak menentukan mAP atau resolusi terbaik secara umum.

## Tensor Neck dan kuantisasi

P3/P4/P5 diambil tepat sebelum Detect dari L16/L19/L22 dengan stride 8/16/32. Batch satu dilepas saat menyimpan NPY (C×H×W). FP32 adalah tensor model, INT8 adalah masukan simulasi Head. Backbone dan Neck tetap dalam float. Tidak ada perubahan arsitektur.

| Input | P3 | P4 | P5 | s3 | s4 | s5 | Scale logit bersama |
|---|---|---|---|---:|---:|---:|---:|
| 160 | 64×20×20 | 128×10×10 | 256×5×5 | 0,03837663 | 0,03591413 | 0,09275934 | 1,06319676 |
| 320 | 64×40×40 | 128×20×20 | 256×10×10 | 0,03828589 | 0,03642541 | 0,09039805 | 0,92838704 |
| 640 | 64×80×80 | 128×40×40 | 256×20×20 | 0,03817434 | 0,03534803 | 0,08822699 | 0,98771334 |

- py/ultra_adapter.py menggabungkan BatchNorm dengan bobot Conv untuk referensi Head. py/quantize.py memakai kalibrasi max-abs per resolusi pada gambar uji itu sendiri. Scale input = max(abs(x))/127, zero point 0, pembulatan NumPy dan saturasi ke [−128,127]. Bobot simetris per channel keluaran [−127,127]. Bias INT32 memakai scale input × scale bobot.
- Akumulator integer direkuantisasi dengan multiplier unsigned 16 bit dan shift per channel. Shift aktual 20–28 pada ketiga resolusi. SiLU memakai LUT 256 entri. Jarak box INT16 dengan FB=5 bernilai 1/32 satuan grid per LSB. Skor sigmoid unsigned 16 bit.
- Parameter presisi penuh, statistik, scale bobot, bias, multiplier dan shift untuk 24 layer ada di [160](phase_2a/golden/160/quantization.json), [320](phase_2a/golden/320/quantization.json) dan [640](phase_2a/golden/640/quantization.json). Gunakan paket dari resolusi yang sama. Kalibrasi satu gambar belum mewakili distribusi dunia nyata.

## Paket acuan simulasi

Setiap subdirektori resolusi di [golden](phase_2a/golden/) memuat input_rgb.npy, predictions.npy, P3/P4/P5 dengan sufiks _fp32.npy, _int8.npy, _float_box.npy dan _float_cls.npy, dua PNG, metadata, deteksi dan parameter kuantisasi.

Untuk tb_head.v, salin prog.hex, wgt.hex, par.hex, lut.hex, sig.hex dan act_init.hex ke direktori simulasi baru beserta meta.json, act_golden.hex, box_golden.hex dan rows_golden.txt. Gunakan LANES=16, LOGL=4, K=100, nc=80. Parameter bawaan K=300 perlu di-override. Program 224 word, bobot 9503 word, parameter 1516 word, LUT 4608 word, sigmoid 256 word. ACT tersusun HWC dengan channel terkecil di byte paling rendah. Satu word ACT atau WGT berisi 16 byte. Setiap baris golden memuat x1,y1,x2,y2 dalam seperempat piksel letterbox, skor dibagi 65535 saat dekode, lalu ID kelas. Bandingkan seluruh 100 baris sebelum threshold melalui py/check.py setelah simulasi nanti.

| Input | Base internal ACT P3/P4/P5 | Input word | +actwords | +boxwords | AAW/BAW minimum |
|---|---|---:|---:|---:|---|
| 160 | 0/1600/2400 | 2800 | 9425 | 2100 | 14/12 |
| 320 | 0/6400/9600 | 11200 | 37700 | 8400 | 16/14 |
| 640 | 0/25600/38400 | 44800 | 150800 | 33600 | 18/16 |

Pada 640, periksa juga lebar jalur host bila memakai AXI. Muatan ACT pada 160 saja 150.800 byte dan WGT 152.048 byte. Total 302.848 byte melebihi BRAM 270 KiB Zybo Z7-10 sebelum memori lain. [Fase 1C](PHASE_1C_BRIDGE_FIX.md) memakai Small 128 channel dan shift Q8.8 sederhana. Referensi pretrained ini memerlukan Small 64 channel dan scale terkalibrasi. Gunakan jalur muat langsung Head untuk pembandingan awal. Kesiapan bitstream dan kinerja FPGA belum diuji.

## Reproduksi dan verifikasi

Jalankan dari root proyek memakai .venv yang telah diverifikasi. Generator menolak direktori keluaran yang sudah ada. Untuk instalasi ulang di lingkungan terpisah, ambil dua wheel +cpu dari indeks resmi PyTorch CPU sebelum memasang versi paket lain di requirements.txt. Pertahankan nama dan hash checkpoint sesuai source.json.

~~~bash
.venv/bin/python -B -m pip check
.venv/bin/python -B phase_2a/verify.py phase_2a/golden
out=$(mktemp -d)
.venv/bin/python -B phase_2a/reference.py "$out/replay"
.venv/bin/python -B phase_2a/verify.py "$out/replay"
diff -qr phase_2a/golden "$out/replay"
~~~

[Verifier](phase_2a/verify.py) memeriksa SHA-256, mendekode kembali instruksi, bobot, parameter, LUT dan aktivasi dari HEX lalu menjalankan ulang py/golden.py. Ketiga ukuran cocok persis untuk semua ACT dan BOX pada tabel dan 100/100 baris per ukuran. Ini memeriksa serialisasi serta konsistensi Python, belum kesetaraan dengan RTL. Eksekusi kedua menghasilkan 86 file dalam [manifest](phase_2a/golden/SHA256SUMS) yang identik byte demi byte pada mesin ini.

Tidak ada perubahan pada RTL, testbench, gambar sumber atau data test32. Vivado tetap di laptop rekan. Tidak ada commit atau push. Fase berhenti setelah pembuatan dan verifikasi referensi Python.
