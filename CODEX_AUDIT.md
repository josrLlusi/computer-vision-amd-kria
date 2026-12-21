# Audit repositori FPGA YOLO26 dan rencana migrasi ke Zybo Z7-10

Audit statis 21 Desember 2026 · HEAD `c3d7ae8` beserta perubahan lokal · Target `xc7z010clg400-1`

## 1. Kesimpulan dan batas bukti

Tujuan proyek adalah mendeteksi objek pada gambar nyata dengan FPGA fisik, mempertahankan RTL yang sudah berfungsi, dan mengutamakan kebenaran inferensi sebelum FPS. Target awal AMD Kria diganti dengan Digilent Zybo Z7-10.

**Mulai dengan Detect Head pada PL, menggunakan feature map dari model pretrained di host.** Setelah hasilnya cocok dengan referensi integer, pindahkan Backbone dan Neck secara bertahap ke PL. Gunakan DDR3 untuk bobot dan tensor besar, BRAM untuk sebagian data yang sedang diproses, serta satu mesin komputasi yang dipakai bergiliran.

Tiga hambatan utama adalah bobot lokal sintetis, perbedaan operator terhadap YOLO26n, serta kebutuhan memori dan paralelisme yang melebihi XC7Z010. Mengubah part Vivado saja tidak menyelesaikan ketiganya. Kelayakan jaringan lengkap di PL masih harus dibuktikan.

Audit mencakup sumber RTL, skrip, testbench, artefak lokal, laporan yang tersedia, tool, dan diff pengguna. Tidak ada simulasi, sintesis, instalasi, atau uji board baru selama audit. Risiko siklus dan handshake di bawah berasal dari pembacaan kode. Angka hasil terdahulu dipisahkan dari perhitungan kapasitas dan usulan desain.

## 2. Identitas model

Skrip inferensi dan ekstraksi mengacu pada `yolo26n.pt`. Adapter Head memakai `one2one_cv2` dan `one2one_cv3`. Targetnya **YOLO26n Nano**, varian deteksi end-to-end one-to-one. Checkpoint lokal belum ditemukan sehingga versi bobot aktual belum bisa diautentikasi.

[Konfigurasi resmi Ultralytics](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/26/yolo26.yaml) mencantumkan depth 0,50, width 0,25, 2.572.280 parameter dan 6,1 GFLOPs. Referensi COCO memiliki 80 kelas, tiga skala dan masukan Detect 64/128/256 channel. Resolusi acuan proyek 640×640. Data lokal lima kelas hanya untuk uji. Saat memperoleh checkpoint, rekam versi Ultralytics, hash checkpoint, daftar kelas, graph aktual dan bentuk tensor agar referensi dapat direproduksi.

## 3. RTL dan integrasi

Ada 29 file utama di `rtl/`. Jalur `yolo_top.sv` menerima RGB Q16.16, menjalankan L0–L8, mengubah fitur menjadi Q8.8, lalu menjalankan SPPF, C2PSA dan Neck. Bridge mengemas empat nilai INT8 per word host 32 bit ke ACT RAM. Head menjalankan program konvolusi, post-processing dan Top-K hingga menghasilkan baris deteksi.

### Backbone

| Layer | Operator | Output pada 640×640 | Penilaian |
|---|---|---|---|
| L0 | Conv s2 | 320×320×16 | Tersedia |
| L1 | Conv s2 | 160×160×32 | Tersedia |
| L2 | C3k2 | 160×160×64 | Mode sederhana sesuai target struktur |
| L3 | Conv s2 | 80×80×64 | Tersedia |
| L4 | C3k2 | 80×80×128 | Cabang P3 dan masukan L5 |
| L5 | Conv s2 | 40×40×128 | Tersedia |
| L6 | C3k2 | 40×40×128 | Perlu C3k, cabang P4 |
| L7 | Conv s2 | 20×20×256 | Tersedia |
| L8 | C3k2 | 20×20×256 | Perlu C3k |
| L9 | SPPF | 20×20×256 | Validasi pooling dan residual |
| L10 | C2PSA | 20×20×256 | Koreksi attention, keluaran P5 |

- `backbone_l0_l5.sv` mengintegrasikan bagian awal. `conv3x3_s2.sv` dan `conv_kxk.sv` menyediakan konvolusi fixed-point, line buffer dan pemuatan HEX. Pertahankan parameter ukuran, paralelisme dan protokol valid/ready sebagai dasar validasi.
- `c3k2.sv` memakai satu Bottleneck dengan shortcut dan c3k=False. L6 dan L8 di top memakai blok ini, sedangkan graph resmi membutuhkan c3k=True. Mengganti bobot saja tidak cukup.
- `stream_fifo.sv` membaca memori secara asynchronous melalui mem[rd_ptr]. Untuk RAM besar, coba pembacaan sinkron dengan output register dan uji ulang stall, latency serta urutan data. Periksa pemetaan BRAM setelah sintesis.
- `yolo_sppf.v` dan `yolo_maxpool2d.v` menangani pooling dan penggabungan fitur. Periksa padding, alignment dan shortcut L9 terhadap checkpoint.
- `yolo_c2psa.v`, `yolo_psa_block.v` dan `yolo_attention.v` menangani cabang attention. Perkalian QK lokal yang dipotong ke fixed-point lalu dikalikan V belum mereproduksi attention spasial lengkap dengan softmax antarposisi. Jalankan sementara di ARM bila perlu. Periksa juga kemampuan jalur valid-only L9/L10 menghadapi FIFO penuh.
- `yolo_line_buffer.v` dan `yolo_silu.v` mendukung jalur konvolusi Q8.8. Validasi batas baris, pembulatan, saturasi dan fungsi aktivasi. `yolo26_stage_demo.v` adalah integrasi stage untuk pengujian terpisah.

### Neck

`yolo_neck_fusion.v` menggabungkan P5 dengan P4 dan P3 melalui `yolo_upsample.v` serta `yolo_concat.v`, lalu membentuk jalur bottom-up dengan skip connection. Pertahankan struktur fusion setelah memeriksa urutan channel dan backpressure.

| Temuan | Dampak dan tindakan |
|---|---|
| P3_CH dipakai untuk input dan output Small | Backbone L4 memang 128 channel, tetapi L16 harus 64. Pisahkan parameter input dan output. Medium/Large tetap 128/256. |
| Tiga instans awal memakai C3K_MODE(0) | L13, L16 dan L19 membutuhkan C3k. Periksa juga konfigurasi khusus L22 terhadap checkpoint. |
| `yolo_conv_downsample.v` menyalin irisan data pada posisi terpilih | Ganti dengan Conv 3×3 stride 2 berbobot untuk L17 dan L20. |
| `yolo_conv.v` menginisialisasi bobot dengan pola 0x0040 + (i mod 5) × 0x0010 | Beberapa pemanggil menonaktifkan penulisan konfigurasi. Sediakan jalur muat bobot dan bias asli. |
| Loop output × input × kernel | Conv 128→128, 3×3 melibatkan 147.456 perkalian per posisi. Hindari implementasi seluruhnya serentak. Jadwalkan MAC bergiliran. |

Evaluasi reuse `yolo_c3k2.v`, `yolo_c3k.v` dan `yolo_bottleneck.v` untuk struktur internal. Bedakan keluarga modul Q8.8 ini dari `c3k2.sv` Q16.16. Verifikasi parameter, split, residual dan urutan concat per layer.

### Detect Head

| File di rtl/ | Peran dan strategi |
|---|---|
| conv_engine.v | Mesin berbasis instruksi untuk konvolusi INT8. Prioritas reuse dengan LANES lebih kecil. |
| det_post.v | Decode dan post-processing. Pertahankan dan bandingkan hasil integer. |
| topk_sorter.v | Seleksi kandidat. Kurangi K dan sesuaikan lebar indeks. |
| ram_tdp.v | RAM dua port. Ubah konfigurasi ACT dan ukuran buffer. |
| yolo26_head_core.v | Integrasi program, parameter, bobot, LUT, aktivasi, box dan hasil. Pertahankan antarmuka bila memungkinkan. |
| yolo26_head_axil.v | Kontrol dan akses host AXI4-Lite. Uji melalui PS. |
| yolo26_head_kria_top.v | Wrapper lama. Simpan dan buat wrapper Zybo terpisah. |

Default Kria memakai LANES=16, K=100, D_PROG=224, D_PAR=1516, D_WGT=9503, D_LUT=4864, D_ACT=37700 dan D_BOX=8400. Jangan mencampur konfigurasi ini dengan metadata test32.

Simpan `v1_reference/` sebagai pembanding historis. Lima RTL lama mencakup conv_engine, det_post, ram_sync, topk_sorter dan yolo26_head_top. Pisahkan daftar sumber lama dari build utama untuk menghindari definisi modul ganda.

## 4. Bobot dan kuantisasi

Tidak ditemukan checkpoint PT, ONNX atau NPZ di area proyek yang diperiksa. `.gitignore` mengecualikan PT, ONNX, HEX dan sejumlah data hasil generator. Gambar `assets/gambar_tes.jpeg` tersedia.

| Layer | Jumlah entri bobot HEX lokal |
|---|---:|
| L0 | 432 |
| L1 | 4.608 |
| L2 | 6.400 |
| L3 | 36.864 |
| L4 | 25.600 |
| L5 | 147.456 |
| L6 | 29.696 |
| L7 | 294.912 |
| L8 | 118.784 |
| **Total** | **664.752** |

Ke-21 file bobot masing-masing hanya memuat 00000400 (0,015625 Q16.16). Ke-21 file bias memuat 00000100 (0,00390625). Gunakan untuk uji aliran data saja. `sigmoid_lut.hex` memiliki 1.809 nilai unik. Akurasi LUT belum diuji.

### Infrastruktur Python

| Lokasi | Fungsi |
|---|---|
| scripts/inferensi_dasar.py, ekspor_onnx.py | Inferensi Ultralytics dan ekspor model |
| scripts/ekstrak_uji_1channel.py, ekstrak_uji_multichannel.py | Vektor pengujian konvolusi |
| scripts/ekstrak_uji_backbone.py, extract_gold_data.py | Referensi dan ekstraksi. Mode C3k2 saat ini terbatas pada L2/L4, chain sampai L5. Lengkapi L6–L22. |
| scripts/validasi_simulasi.py, validasi_simulasi_multich.py, validasi_backbone.py | Pembandingan hasil RTL |
| py/ultra_adapter.py | Ekstraksi feature map dan cabang one-to-one, folding BatchNorm |
| py/quantize.py, golden.py | Kuantisasi dan referensi integer Head |
| py/gen_test.py, check.py | Data sintetis dan pemeriksaan dump |
| py/run_image.py, coco_eval.py, accuracy_report.py | Inferensi gambar, evaluasi COCO dan fidelity numerik |
| py/make_top.py, parse_stat.py | Generator wrapper dan parsing statistik |
| kria/kria_host.py | Referensi akses host Kria untuk adaptasi PS Zybo |

Head memakai aktivasi INT8 per tensor, bobot INT8 per output channel, bias INT32, multiplier unsigned 16 bit, shift 6 bit, LUT SiLU 256 entri dan satu scale logit bersama agar skor tiga skala dapat dibandingkan.

Bridge Q16.16→Q8.8 membuang presisi dan melakukan saturasi. Pada Q8.8→INT8, `yolo_top.sv` menggeser aritmetis delapan bit. Python menghitung clip(round(x/s), -128, 127). Contohnya 0,75 menghasilkan 0 setelah shift dan 75 bila s=0,01. Terapkan scale terkalibrasi per masukan Head, pembulatan dan saturasi yang sama dengan referensi. Uji angka negatif, batas dan nilai kecil.

## 5. Testbench, artefak dan hasil

| Testbench di tb/ | Cakupan |
|---|---|
| tb_conv3x3.sv | Konvolusi satu channel |
| tb_conv3x3_multich.sv | Konvolusi multichannel dan watchdog |
| tb_backbone.sv | Conv, C3k2 dan chain Backbone |
| tb_yolo_conv.v | Pemeriksaan blok konvolusi |
| tb_yolo_c3k2.v | Pemeriksaan mode C3k2 |
| tb_yolo_c2psa.v | Pemeriksaan C2PSA |
| tb_yolo_sppf.v | Pemeriksaan SPPF |
| tb_yolo_neck_fusion.v | Streaming Neck, bukti numerik terbatas |
| tb_yolo26_integration.v | Integrasi stage P5 |
| tb_head.v | Dump hasil Head untuk dibandingkan |
| tb_axil.v | Pemuatan, eksekusi dan pembacaan melalui AXI4-Lite |
| tb_yolo_top.sv | Integrasi streaming dengan Head, perubahan lokal aktif |

Ada juga `v1_reference/tb/tb_head.v`. Skrip `run_tests.sh` menggunakan Icarus dan mencakup variasi grid, K, jumlah kelas, channel yang tidak habis dibagi LANES, grid nonpersegi serta akses AXI. Tersedia `run_real_size.sh` dan `sim/run_sim.do`, `sim/run_sim_backbone.do`, `sim/run_sim_multich.do`.

### Data lokal sim/test32

`meta.json` mencatat LANES=16, nc=5, FB=5, 24 layer, 224 program word, 18.760 weight word, 1.883 parameter word, 4.608 LUT word, 176 input word internal, 453 ACT word total, 84 box word, maxdet=16 dan 16 baris referensi. Grid 4×4, 2×2 dan 1×1. Tersedia prog.hex, wgt.hex, par.hex, lut.hex, sig.hex, act_init.hex, act_golden.hex, box_golden.hex dan rows_golden.txt.

Input sintetis RGB top berbeda dari aktivasi awal uji Head mandiri. Untuk membandingkan keluaran, jalankan referensi dengan tensor yang persis sama. Artefak golden saja belum membuktikan keberhasilan simulasi.

### Laporan accuracy_report.md

Eksperimen 16 Head/input acak pada ukuran 160 dengan dimensi 64/128/256, 80 kelas, max_det=300 dan FB=5 melaporkan RMSE logit 0,0548, korelasi terburuk 0,99903, RMSE box 2,756 piksel dan galat maksimum 24,83 piksel. Pada threshold 0,7, precision/recall/F1 terhadap float adalah 0,5743/0,5484/0,5611. Ini mengukur kesetiaan kuantisasi sintetis. Belum ada bukti mAP COCO atau log deteksi end-to-end pretrained yang tervalidasi pada board.

## 6. Perubahan lokal dan risiko integrasi

Sebelum pembuatan dokumen, Git menunjukkan satu file tracked berubah, `tb/tb_yolo_top.sv` (+30/−17), serta `.venv/`, `sim/test32/` dan `tb/tb_yolo_top.sv.bak` belum dilacak. Tidak terlihat perubahan staged. Pertahankan semuanya.

Diff mengubah base P4/P5 dari 512/640 menjadi 128/160, mengatur D_PROG/PAR/WGT/LUT/ACT/BOX menjadi 224/1883/18760/4608/1024/512, memasukkan lima file Head melalui readmemh, menambah monitoring busy/done/cycles, timeout dua juta siklus pada 100 MHz dan syarat head_done untuk PASS.

### Temuan prioritas pada rtl/yolo_top.sv dan tb/tb_yolo_top.sv

1. **Satuan alamat.** Bridge memakai word host 32 bit. hostmux mengonversi alamat ke word internal 128 bit pada LANES=16. Untuk IMG=32 dan channel RTL saat ini, gunakan tabel berikut.

| Fitur | Piksel | Word host/piksel | Rentang host | Base internal |
|---|---:|---:|---|---:|
| P3 | 16 | 32 | 0–511 | 0 |
| P4 | 4 | 32 | 512–639 | 128 |
| P5 | 1 | 64 | 640–703 | 160 |

Total 704 word host setara 176 word internal. Base lokal 128 dan 160 pada sisi host menimpa P3. Hitung ulang semua base ketika channel Small menjadi 64 atau LANES berubah.

2. **Lebar alamat bobot.** WAW=14 menjangkau 16.384 lokasi. D_WGT=18.760 memerlukan minimal 15 bit. conv_engine memotong alamat ke WAW. Cocokkan juga K=16, indeks, depth dan field program dengan metadata.
3. **Word terakhir.** Di sekitar baris 374–489, bridge_we terdaftar tetapi bridge_active bergantung pada state saat ini. Saat kembali ke B_IDLE, mux dapat memilih host ketika word terakhir masih menunggu ditulis. Pertahankan kepemilikan mux sampai transaksi diterima. Hitung write aktual setelah mux, cek byte enable, alamat dan data RAM. Counter bridge_we saja bisa memberi PASS palsu.
4. **Interleaving.** Satu pix_cnt dipakai ketiga skala. Bila output berselang-seling, posisi dapat tercampur. Gunakan counter terpisah dan picu Head setelah seluruh write P3/P4/P5 selesai, termasuk word terakhir.
5. **Watchdog.** Timeout baru dimulai setelah head_triggered. Tambahkan watchdog global sejak input pertama untuk menangkap deadlock sebelumnya. Uji stall acak, X/Z dan urutan transaksi.
6. **Konfigurasi 640.** P3/P4/P5 membutuhkan 204.800 + 51.200 + 25.600 = 281.600 word host. HAW=18 hanya menjangkau 262.144. D_ACT=37.700 pada LANES=16 menampung 150.800 word host. Perbaiki layout dan kapasitas bersama, termasuk workspace sementara.

## 7. Tool dan jalur build

Vivado, Icarus Verilog, Verilator dan Yosys tidak ditemukan dalam pencarian lingkungan yang dapat diakses. XSim tidak ada di PATH. Ada virtual environment lokal, namun dependensi proyek belum diverifikasi. Dua launcher simulator ditemukan.

- `/home/marco/intelFPGA/20.1/modelsim_ase/bin/vsim`
- `/home/marco/altera_lite/25.1std/questa_fse/bin/vsim`

Lisensi dan keberhasilan eksekusi belum diuji. Gunakan simulator yang mendukung SystemVerilog untuk RTL generik. Untuk bitstream, siapkan Vivado dengan device support Zynq-7000. `kria/vivado_synth.tcl` bertanda belum diuji, menargetkan Head saja secara out-of-context pada xck26-sfvc784-2LV-c dan 200 MHz. Buat alur terpisah untuk Zybo, termasuk PS, clock, reset, constraint dan integrasi AXI.

## 8. Kapasitas dan bottleneck

[AMD DS190](https://docs.amd.com/api/khub/documents/juMnxca71Tf2gfjmNyjM8A/content?Ft-Calling-App=ft%2Fturnkey-portal&Ft-Calling-App-Version=5.1.65&download=true&locationValue=viewer#page=3) dan [Digilent Zybo Z7](https://digilent.com/blog/introducing-the-zybo-z7/) menjadi acuan kapasitas. Zybo Z7-10 memiliki ARM Cortex-A9 dual-core dan DDR3 1 GB.

### Profil tersimpan

`synth/profiles.txt` dan `synth/profiles_yosys.txt` mencatat angka yang sama. Skrip Yosys menggunakan keluarga xcup dan top yolo26_head_kria_top. Persentase berikut hanya membandingkan angka Head lama dengan kapasitas target. Hasil mapping XC7Z010 dapat berbeda.

| Resource | Zybo | Balanced 16 lane | Lean 8 lane |
|---|---:|---:|---:|
| LUT | 17.600 | 18.055 (102,6%) | 14.497 (82,4%) |
| FF | 35.200 | 8.034 (22,8%) | 7.532 (21,4%) |
| DSP48E1 tersedia di Zybo | 80 | 40 DSP (50%) | 32 DSP (40%) |
| BRAM36 | 60 (270 KiB) | 56,5 (94,2%) | 36,5 (60,8%) |
| URAM | 0 | 36 | 18 |

Kedua profil memakai K=100. Backbone, Neck dan integrasi PS belum tercakup. Belum ada hasil place and route Zybo.

### Memori

- `rtl/ram_tdp.v` menetapkan ACT_RAM_STYLE default "ultra" pada ram_tdp_act. Gunakan "block" untuk buffer lokal dan verifikasi hasil inferensi. Satu URAM288 setara kapasitas nominal delapan BRAM36. Jika seluruh kapasitas blok lama dipertahankan, Balanced setara 344,5 BRAM36 dan Lean 180,5. Packing dan port aktual dapat berbeda.
- ACT default menampung 37.700 × 16 = 603.200 byte atau sekitar 589 KiB. Bobot test32 saja membutuhkan 18.760 × 16 = 300.160 byte. Keduanya masing-masing melampaui seluruh BRAM Zybo. Mengurangi LANES perlu diikuti regenerasi program dan layout. Jumlah byte bobot tidak otomatis berkurang.
- Bobot lokal L0–L8 memerlukan 2,54 MiB pada 32 bit, 1,27 MiB pada 16 bit atau sekitar 649 KiB pada INT8, belum termasuk sisa jaringan.
- FIFO utama berukuran luas feature map ditambah delapan entri. Neck memiliki FIFO tambahan. Berikut payload tiga fitur Q8.8 pada channel 128/128/256, tanpa padding, line buffer, workspace, bobot dan overhead fisik.

| Input | P3 KiB | P4 KiB | P5 KiB | Total KiB |
|---|---:|---:|---:|---:|
| 640² | 1.600 | 400 | 200 | 2.200 |
| 320² | 400 | 100 | 50 | 550 |
| 160² | 100 | 25 | 12,5 | 137,5 |
| 96² | 36 | 9 | 4,5 | 49,5 |
| 64² | 16 | 4 | 2 | 22 |
| 32² | 4 | 1 | 0,5 | 5,5 |

Resolusi kecil mengurangi aktivasi. Bobot tetap membutuhkan strategi penyimpanan tersendiri. Gunakan buffer per layer atau tile dan DDR3 untuk data berumur panjang, terutama skip connection.

## 9. Arsitektur usulan

PS menangani gambar statis, preprocessing, penjadwalan, operator sementara dan visualisasi. DDR3 menyimpan bobot, aktivasi dan skip connection. AXI4-Lite melalui GP mengontrol PL. Mulai dengan transfer sederhana dan pertimbangkan HP/DMA bila pengukuran memerlukannya. PL memakai BRAM lokal, mesin INT8 bersama, aktivasi, pooling, Head dan Top-K. Pertahankan format lama sebagai referensi numerik saat migrasi.

Usulan eksperimen awal adalah clock PL 50 MHz, LANES=4, K=10–20, bobot dan aktivasi INT8, akumulator INT32. Gunakan 32² untuk debug, 64² atau 96² untuk validasi dan coba 160² untuk inferensi awal jika pemetaan memungkinkan. Pilih resolusi yang juga menghasilkan deteksi pada model float. Semua angka merupakan titik awal, bukan hasil pengukuran.

## 10. Rencana implementasi dan kriteria lulus

| Fase | Pekerjaan | Kriteria lulus |
|---|---|---|
| 0. Baseline | Lindungi perubahan lokal dan artefak test32. Verifikasi simulator, dependensi Python dan Vivado. Pisahkan output eksperimen. | Baseline dapat direproduksi dengan versi tool dan parameter tercatat. |
| 1. Integrasi 32² | Koreksi base, WAW, K, transaksi terakhir dan counter. Tambahkan watchdog global, assertion X/Z, stall acak dan monitor RAM. | Seluruh 704 word konfigurasi lama cocok alamat dan datanya, tanpa tumpang tindih. Head selesai dan hasil cocok untuk input identik. |
| 2. Referensi pretrained | Siapkan checkpoint dan gambar. Rekam preprocessing, box, skor, kelas, tensor L0–L22 dan one-to-one Head. Fold BatchNorm dan kalibrasi dengan gambar representatif. | Bentuk dan nilai referensi tiap layer serta scale dapat direproduksi. |
| 3. Head nyata di simulasi | Masukkan fitur Neck Python dan bobot pretrained. Regenerasi program untuk empat lane dan K kecil. Bandingkan ACT, box, logit dan rows terhadap golden integer. | Hasil integer cocok. Selisih terhadap float dilaporkan terpisah. |
| 4. Port Head | Buat wrapper Zybo, hapus kebutuhan URAM, kecilkan workspace dan muat bobot per layer atau tile. Sintesis, periksa utilization hierarkis, place and route dan timing. | Muat pada XC7Z010 tanpa URAM, timing terpenuhi dan antarmuka teruji. |
| 5. Board fisik | Buat block design PS, DDR3, reset, clock dan AXI. Muat bitstream, kirim bobot dan fitur gambar nyata, baca hasil melalui ARM. | Head PL menghasilkan kelas, skor dan box yang cocok dengan simulasi. Backbone dan Neck pada tahap ini masih di host. |
| 6. Backbone | Pindahkan L0, L1, L2, L3, L4, L5, L6, L7, L8, SPPF lalu C2PSA secara berurutan. Koreksi C3k dan attention. Pakai ulang mesin konvolusi dan DDR. | Setiap layer lulus pembandingan sebelum layer berikutnya. Catat operator yang masih di PS. |
| 7. Neck | Pisahkan channel, perbaiki C3k2, downsample berbobot, pemuatan parameter, skip DDR dan requantization. | Tiga tensor 64/128/256 sesuai dengan masukan Head terkalibrasi. |
| 8. Inferensi penuh | Jalankan gambar statis dari preprocessing hingga hasil. Uji beberapa gambar dan kelas. Evaluasi akurasi, latency dan penggunaan resource. Naikkan resolusi bertahap. | Hasil board dapat direproduksi dan dibandingkan dengan PyTorch. Laporkan pembagian PS/PL. Optimalkan FPS setelah validasi. |

Anggaran awal Head untuk menyisakan ruang integrasi adalah maksimal 13.000 LUT, 25.000 FF, 50 DSP, 45 BRAM36, nol URAM dan clock 50 MHz. Sesuaikan setelah hasil Vivado tersedia.

### Prioritas

- **P0** — Perbaiki pengalamatan dan write bridge, dapatkan bobot asli, hilangkan ketergantungan URAM, koreksi channel Small dan downsample sebelum mengklaim kesetaraan penuh.
- **P1** — Validasi C3k2, attention, kuantisasi, FIFO, paralelisme dan tool target. Vivado dibutuhkan sebelum deployment.
- **P2** — Ukur transfer dan optimalkan DMA serta penjadwalan DDR.
- **P3** — Tambahkan kamera dan optimasi real-time setelah deteksi gambar statis terbukti.

Milestone fisik pertama adalah Head pretrained di PL. Tujuan akhir tetap inferensi dari gambar sampai deteksi dengan operator jaringan dipindahkan ke FPGA secara bertahap. Keberhasilan handshake, hasil numerik integer, akurasi model dan keberhasilan implementasi fisik harus dilaporkan terpisah.
