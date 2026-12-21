# Baseline simulasi Zybo Z7-10

21 Desember 2026, HEAD c3d7ae8 dengan perubahan lokal tb/tb_yolo_top.sv dan data sim/test32.

**Dari 12 testbench utama, 9 lulus, 2 gagal sebelum pengujian fungsional dan 1 belum selesai.** Backbone L0–L5 dan Head mandiri cocok bit demi bit dengan referensi integer pada data sintetis. Inferensi pretrained dari gambar hingga deteksi dan implementasi fisik belum diverifikasi. Tiga skenario versi lama dilaporkan terpisah.

## Pembagian kerja

- Laptop pengembang menangani RTL, simulasi fungsional Questa atau ModelSim, referensi Python, ekstraksi dan kuantisasi bobot serta penyusunan Tcl yang dapat dijalankan ulang. Vivado tidak akan dipasang di sini.
- Laptop rekan menjalankan Vivado untuk sintesis, implementasi dan bitstream xc7z010clg400-1. Verifikasi Vivado pada fase 0 CODEX_AUDIT.md berlaku di laptop rekan.
- Saat menyiapkan serah terima, sertakan versi sumber dan Vivado, daftar RTL, parameter, data inisialisasi beserta checksum, XDC, konfigurasi PS dan Tcl dengan path relatif. Minta log, laporan utilization hierarkis, timing, DRC dan bitstream dari build yang sama. Tahap ini belum dijalankan.

## Lingkungan lokal

ModelSim Intel FPGA Starter 2020.1 menjalankan regresi. Questa Altera Starter 2025.2 juga lulus tb_yolo_conv. Untuk sesi Questa gunakan SALT_LICENSE_SERVER yang menunjuk file lisensi lokal sesuai konfigurasi shell pengguna. Tidak ada perubahan permanen pada konfigurasi. Sandbox memblokir syscall ModelSim dan socket Questa sehingga simulasi dijalankan di luar sandbox dalam direktori sementara.

Python .venv 3.10.12, NumPy 2.2.6, pip 26.3. pip check lulus. Import golden dan quantize serta uji saturasi quantize_input berhasil. PyTorch, torchvision, Ultralytics, Pillow, OpenCV, ONNX dan pycocotools tidak tersedia di .venv. Ekstraksi pretrained belum diuji.

## Baseline fungsional

Semua pengujian memakai salinan terisolasi. Jalankan generator dalam direktori kerja terpisah agar HEX asli tidak tertimpa. Untuk regresi shell yang memanggil Icarus, adaptor sementara meneruskan parameter -P sebagai -g ModelSim, plusarg dan data dari generator asli, lalu menjalankan checker Python asli. Adaptor tidak dimasukkan ke repositori. Skrip shell asli masih membutuhkan Icarus jika dijalankan langsung.


### Hasil per testbench utama

| File di tb/ | Status | Bukti dan cakupan |
|---|---|---|
| tb_yolo_conv.v | PASS | 64 keluaran masing-masing untuk 1×1 dan 3×3, termasuk uji di Questa |
| tb_yolo_c3k2.v | PASS | 64 keluaran mode standar dan 64 mode C3k |
| tb_yolo_sppf.v | PASS | 64/64 keluaran |
| tb_yolo_c2psa.v | PASS | 64/64 keluaran |
| tb_yolo26_integration.v | PASS | Stage P5, 64/64 piksel setelah downsampling |
| tb_conv3x3_multich.sv | PASS | 32×32, 3.079 siklus, selisih maksimum 0 LSB |
| tb_backbone.sv | PASS | L0–L5, 32×32, satu frame, 16.407 siklus, 0 mismatch |
| tb_head.v | PASS | A–E dan 160×160, ACT, box dan baris deteksi cocok |
| tb_axil.v | PASS | A dan C, ID cocok, IRQ aktif, ACT dan baris deteksi cocok |
| tb_yolo_neck_fusion.v | FAIL | Dua kesalahan sintaks saat kompilasi |
| tb_conv3x3.sv | FAIL | Berhenti pada waktu nol, data tidak tersedia dan interface tidak sesuai |
| tb_yolo_top.sv | Belum selesai | Elaborasi Questa gagal. ModelSim mulai menerima gambar, hasil akhir belum tersedia |

Lima uji blok pertama lulus menurut pemeriksaan internal masing-masing. Jumlah keluaran yang benar belum menjamin kesetaraan operator dengan Ultralytics. Uji integrasi P5 terpisah dari uji top lengkap.

### Pembandingan fixed-point

Gunakan direktori terpisah per kasus. Jalankan generator sebelum kompilasi untuk menyediakan tb_params.svh atau tb_cfg.svh. Kedua header sempat tidak ditemukan saat kompilasi awal. Generator menyelesaikan masalah ini tanpa perubahan sumber.

| Generator di scripts/ | Validator di scripts/ | Hasil |
|---|---|---|
| ekstrak_uji_multichannel.py --size 32 | validasi_simulasi_multich.py | 100% bit-exact, galat maksimum terhadap float 1,432 × 10⁻⁴, galat relatif L2 2,344 × 10⁻⁵ |
| ekstrak_uji_backbone.py --mode chain --size 32 | validasi_backbone.py | L4 cocok 2.048/2.048 nilai, L5 cocok 512/512, tanpa X/Z, galat relatif terhadap float masing-masing 1,33 × 10⁻⁴ dan 1,22 × 10⁻⁴ |

Kedua testbench memanggil $stop setelah pemeriksaan. Pesan berhenti tersebut normal. Galat terhadap float mengukur efek aritmetika fixed-point dan aproksimasi aktivasi.

### Regresi Head dan AXI4-Lite

Konfigurasi utama memakai 16 lane. Angka memori dalam word dan baris deteksi menyatakan jumlah cocok dibanding jumlah yang diharapkan. Siklus berasal dari counter Head, tanpa estimasi FPS board.

| Kasus | Konfigurasi | Siklus | ACT | Box | Baris |
|---|---|---:|---:|---:|---:|
| A | 5 kelas, K=16 | 33.045 | 296/296 | 336/336 | 16/16 |
| B | 3 kelas, K=300, 84 sel | 34.517 | 296/296 | 336/336 | 84/84 |
| C | 7 kelas, K=40, channel tidak habis dibagi LANES | 136.909 | 1200/1200 | 1344/1344 | 40/40 |
| D | K=40, YXW=5, CW=3, IW=6 | 136.909 | 1200/1200 | 1344/1344 | 40/40 |
| E | K=40, grid 4:3 | 103.249 | 900/900 | 1008/1008 | 40/40 |
| AXI A | K=16, IRQ=1 | 33.045 | 296/296 | Tidak diuji | 16/16 |
| AXI C | K=40, IRQ=1 | 136.909 | 1200/1200 | Tidak diuji | 40/40 |
| 160×160 | 80 kelas, K=300, channel 64/128/256 | 1.411.849 | 9425/9425 | 2100/2100 | 300/300 |

Pada kedua uji AXI, ID terbaca 59323648 sesuai harapan. Pemeriksa memakai --nobox. Berikut hasil run_real_size.sh 160 16 dengan bobot acak.

~~~text
sim/real160_L16: layers=24 act_words=9425 wgt=9503 rows=300
# CYCLES=1411849
# ROWS=300
activation RAM : 9425/9425 words match
box RAM        : 2100/2100 words match
detection rows : 300/300 rows match (rtl has 300)
PASS
~~~

### Pembanding historis v1_reference/tb/tb_head.v

| Kasus | Status | Siklus | Memori aktivasi | Baris |
|---|---|---:|---:|---:|
| A | PASS | 376.040 | 3572/3572 | 16/16 |
| B | PASS | 386.208 | 3468/3468 | 84/84 |
| C | PASS | 1.834.612 | 16368/16368 | 40/40 |

## Log kesalahan dan analisis penyebab

### Lingkungan dan eksekusi

Pesan awal saat menjalankan tool sebelum penyesuaian sesi tersebar pada tiga percobaan.

~~~text
Bad system call
Unable to checkout a license.  Vsim is closing.
Error: couldn't open socket: not owner
~~~

ModelSim dapat berjalan setelah keluar dari sandbox. Untuk Questa, pengaturan lisensi per proses menyelesaikan pemeriksaan lisensi, lalu izin socket di luar sandbox memungkinkan simulasi. Pada percobaan pertama adaptor Head, vlog-7 terjadi karena argumen keluaran tb.vvp ikut diteruskan sebagai sumber. Setelah adaptor sementara memisahkan argumen tersebut, seluruh regresi Head lulus. Tidak diperlukan perubahan RTL untuk pemulihan ini.

### Neck Fusion

~~~text
** Error: (vlog-13069) tb/tb_yolo_neck_fusion.v(113): near "me": syntax error, unexpected IDENTIFIER, expecting ';'.
** Error: (vlog-13069) tb/tb_yolo_neck_fusion.v(145): near "me": syntax error, unexpected IDENTIFIER, expecting ';'.
~~~

Kedua compiler menolak p5_valid_in <= 1 me dan p3_valid_in <= 1 me. Masing-masing diikuti assignment valid. Periksa maksud stimulus sebelum menghapus baris yang rusak. Belum ada bukti perilaku fungsional Neck dari testbench ini.

### Conv satu channel

~~~text
# ** Warning: (vsim-2685) [TFMPC] - Too few port connections for 'dut'.  Expected 8, found 7.
# ** Warning: (vsim-3015) [PCDPC] - Port size (96) does not match connection size (32) for port 'pixel_in'. The port definition is at: /tmp/zybo.AKVctWOV/ms/../rtl/conv3x3_s2.sv(48).
# ** Warning: (vsim-3015) [PCDPC] - Port size (512) does not match connection size (32) for port 'pixel_out'. The port definition is at: /tmp/zybo.AKVctWOV/ms/../rtl/conv3x3_s2.sv(53).
# ** Warning: (vsim-3722) tb/tb_conv3x3.sv(15): [TFMPC] - Missing connection for port 'ready_in'.
# ** Warning: (vsim-7) Failed to open readmem file "tb_weight.hex" in read mode.
# ** Warning: (vsim-7) Failed to open readmem file "tb_bias.hex" in read mode.
# ** Warning: (vsim-3534) [FOFIR] - Failed to open file "tb_input_640x640.hex" for reading.
# ERROR: File tb_input_640x640.hex tidak ditemukan!
~~~

Pembukaan input yang gagal memicu $finish pada waktu nol. Ringkasan simulator dapat mencatat nol error karena testbench hanya mencetak pesan. Generator ekstrak_uji_1channel.py memerlukan torch, memakai satu channel tanpa padding atau bias dan menulis tb_weight_3x3.hex. DUT default memakai tiga channel masuk dan 16 keluar. Testbench memasang bus 32 bit di kedua sisi, membiarkan ready_in terputus dan tidak menggerakkan ready_out. Menambahkan file input saja belum cukup.

### Integrasi top 32×32

Questa menghentikan elaborasi pada konfigurasi yang diuji.

~~~text
# ** Error (suppressible): (vopt-14408) Altera Starter FPGA Edition recommended capacity is 5000 non-OEM instances. There are 6414 non OEM instances. Expect performance to be severely impacted.
# Error loading design
Error loading design
~~~

ModelSim memuat desain. Berikut cuplikan eksekusi pertama.

~~~text
# ** Warning: Design size of 6414 instances exceeds ModelSim - Intel FPGA Starter Edition recommended capacity.
# [145000] Mulai mengirim frame 32x32 (1024 piksel)...
Fatal: vsim caught SIGTERM. Closing vsimk kernel.
Signal SIGTERM caught... Closing vish.
Bad pointer access... Closing vish.
# Error: sig traceback called recursively.
~~~

Batas waktu eksternal 55 dan 90 detik menghentikan dua percobaan. Traceback muncul saat penghentian paksa. Batas ini berbeda dari watchdog simulasi dua juta siklus yang baru dimulai setelah head_triggered. Pesan progres berkala juga menunggu input_done.

Pada percobaan singkat terpisah, waktu kumulatif dihitung dari interval perintah run karena kolom waktu pada keluaran Tcl kosong.

| Waktu simulasi | cnt_in | ready_in |
|---:|---:|---:|
| 200 ns | 4 | 1 |
| 500 ns | 34 | 0 |
| 1.000 ns | 44 | 0 |
| 2.000 ns | 64 | 0 |

Ada kemajuan awal. Beban 6.414 instans kemungkinan memperlambat simulasi. Belum dapat ditentukan apakah pipeline akhirnya macet. Risiko bridge berikut berasal dari [audit statis](CODEX_AUDIT.md) dan belum terbukti sebagai penyebab timeout.

## Perbaikan menurut prioritas

1. **P0 — Pulihkan uji Neck.** Koreksi stimulus pada baris 113 dan 145, kompilasi ulang dan periksa jumlah, urutan serta nilai keluaran tiga skala.
2. **P0 — Tingkatkan observabilitas top.** Pantau input sejak reset, transaksi tiap stage dan write aktual setelah mux. Gunakan watchdog global berbasis siklus dan catat waktu simulasi serta counter terakhir. Uji bridge secara terpisah agar tidak bergantung pada simulasi penuh yang lambat.
3. **P0 — Verifikasi kontrak memori test32.** Untuk channel saat ini, base host 32 bit adalah 0/512/640, sedangkan 0/128/160 memakai word internal 128 bit. Uji 704 write tanpa overlap. D_WGT=18.760 perlu WAW minimal 15. Selaraskan K dengan maxdet=16. Uji word terakhir, interleaving, counter per skala dan start setelah semua write diterima. Gunakan aktivasi yang sama untuk DUT dan golden.
4. **P1 — Selaraskan uji Conv lama.** Tentukan parameter satu channel, padding, bias, SiLU, nama file, lebar port dan handshake yang sama pada generator dan testbench. Pertahankan uji multichannel sebagai kontrol regresi.
5. **P1 — Buat alur regresi permanen.** Sediakan skrip ModelSim/Questa dengan direktori keluaran terisolasi, parameter dari metadata, pemeriksaan file, status gagal untuk timeout dan mismatch, serta log per kasus. Jalankan kembali seluruh kasus yang sudah lulus setelah perubahan.

## Langkah pengembangan berikutnya

- Lengkapi dependency Python secara terpisah, rekam versi dan hash checkpoint YOLO26n. Jalankan gambar nyata, simpan feature map Neck dan kalibrasi skala INT8.
- Bandingkan Head mandiri menggunakan bobot pretrained dengan golden integer pada aktivasi identik. Evaluasi selisih terhadap model float secara terpisah. Ulangi dengan LANES=4 dan K kecil setelah regenerasi layout memori.
- Setelah simulasi stabil, siapkan wrapper Zybo, buffer BRAM tanpa UltraRAM dan rencana pemuatan dari DDR3. Serahkan Tcl beserta input build kepada rekan. Gunakan laporan Vivado rekan untuk menilai kapasitas dan timing sebelum uji board.
