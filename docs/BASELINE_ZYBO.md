# Baseline simulasi Zybo Z7-10

21 Desember 2026, HEAD c3d7ae8 dengan perubahan lokal tb/tb_yolo_top.sv dan data sim/test32.

## Pembagian kerja

- Laptop pengembang menangani RTL, simulasi fungsional Questa atau ModelSim, referensi Python, ekstraksi dan kuantisasi bobot serta penyusunan Tcl yang dapat dijalankan ulang. Vivado tidak akan dipasang di sini.
- Laptop rekan menjalankan Vivado untuk sintesis, implementasi dan bitstream xc7z010clg400-1. Verifikasi Vivado pada fase 0 CODEX_AUDIT.md berlaku di laptop rekan.
- Saat menyiapkan serah terima, sertakan versi sumber dan Vivado, daftar RTL, parameter, data inisialisasi beserta checksum, XDC, konfigurasi PS dan Tcl dengan path relatif. Minta log, laporan utilization hierarkis, timing, DRC dan bitstream dari build yang sama. Tahap ini belum dijalankan.

## Lingkungan lokal

ModelSim Intel FPGA Starter 2020.1 menjalankan regresi. Questa Altera Starter 2025.2 juga lulus tb_yolo_conv. Untuk sesi Questa gunakan SALT_LICENSE_SERVER yang menunjuk file lisensi lokal sesuai konfigurasi shell pengguna. Tidak ada perubahan permanen pada konfigurasi. Sandbox memblokir syscall ModelSim dan socket Questa sehingga simulasi dijalankan di luar sandbox dalam direktori sementara.

Python .venv 3.10.12, NumPy 2.2.6, pip 26.3. pip check lulus. Import golden dan quantize serta uji saturasi quantize_input berhasil. PyTorch, torchvision, Ultralytics, Pillow, OpenCV, ONNX dan pycocotools tidak tersedia di .venv. Ekstraksi pretrained belum diuji.

## Baseline fungsional

Semua pengujian memakai salinan terisolasi. Jalankan generator dalam direktori kerja terpisah agar HEX asli tidak tertimpa. Untuk regresi shell yang memanggil Icarus, adaptor sementara meneruskan parameter -P sebagai -g ModelSim, plusarg dan data dari generator asli, lalu menjalankan checker Python asli. Adaptor tidak dimasukkan ke repositori. Skrip shell asli masih membutuhkan Icarus jika dijalankan langsung.

| Uji | Hasil |
|---|---|
| tb_yolo_conv, tb_yolo_c3k2, tb_yolo_sppf, tb_yolo_c2psa, tb_yolo26_integration | PASS sesuai pemeriksaan internal masing-masing |
| tb_conv3x3_multich | ekstrak_uji_multichannel.py --size 32, 3.079 siklus, validasi_simulasi_multich.py cocok 0 LSB |
| tb_backbone | ekstrak_uji_backbone.py --mode chain --size 32, validasi_backbone.py cocok 2.048 dan 512 nilai, tanpa X/Z |
| tb_head, run_tests.sh LANES=16 | A–E cocok untuk ACT, box dan rows. Berturut-turut 33.045, 34.517, 136.909, 136.909 dan 103.249 siklus |
| tb_head, run_real_size.sh 160 16 | 80 kelas sintetis, 1.411.849 siklus. ACT 9.425/9.425, box 2.100/2.100 dan rows 300/300 cocok |
| tb_axil | A dan C cocok untuk ACT dan 16/40 rows, IRQ aktif. Box tidak diperiksa oleh mode --nobox |
| v1_reference/tb/tb_head.v | A–C lulus pemeriksaan memori aktivasi dan rows versi lama |

## Kegagalan dan batas pengujian

- tb_yolo_neck_fusion.v baris 113 dan 145 gagal dikompilasi di kedua compiler karena ekspresi 1 me tidak valid.
- tb_conv3x3.sv berhenti pada waktu nol. tb_input_640x640.hex, tb_weight.hex dan tb_bias.hex tidak tersedia. Generator lama membutuhkan torch dan menghasilkan tb_weight_3x3.hex tanpa bias. DUT default memakai bus 96/512 bit, sedangkan testbench memakai 32/32 bit. ready_in tidak terhubung dan ready_out tidak diberi stimulus. Perbaiki kontrak testbench dan generator sebelum menilai DUT.
- tb_yolo_top.sv memuat 6.414 instans. Questa menghentikan elaborasi dengan vopt-14408 pada rekomendasi 5.000. ModelSim memperingatkan kapasitas dan belum menyelesaikan frame dalam batas eksternal 55 dan 90 detik. SIGTERM dan traceback terjadi saat dihentikan. Counter input naik menjadi 4, 34, 44 dan 64 pada 200, 500, 1.000 dan 2.000 ns. Belum ada bukti deadlock atau hasil Head. Monitor progres bawaan menunggu input_done dan watchdog Head menunggu head_triggered. Risiko alamat dan bridge pada audit statis belum teruji di jalur lengkap.

Semua vektor numerik di atas sintetis. PASS blok tidak membuktikan akurasi pretrained atau kelayakan sintesis.
