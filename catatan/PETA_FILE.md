# Peta file dan folder

Panduan singkat: setiap file/folder proyek ada di mana dan fungsinya apa.
Terakhir diperbarui: 22 Desember 2026.

## 1. Mau cek apa? Buka di sini

| Yang dicari | Lokasi |
|---|---|
| **Laporan progress (PDF)** | `catatan/laporan/laporan_progress_2026-12-22.pdf` |
| Skrip pembuat PDF (jalankan ulang setelah ada bukti baru) | `catatan/laporan/buat_laporan_progress.py` |
| **Laporan progress tahap 2 (PDF, murni FPGA)** | `catatan/laporan/laporan_progress_tahap2_2026-12-23.pdf` (skrip `catatan/laporan/buat_laporan_tahap2.py`) |
| Catatan harian (apa yang dikerjakan, hasil, temuan) | `catatan/2026-12-21.md`, `catatan/2026-12-22.md` |
| Bukti hasil uji di board Kria (notebook, HTML, CSV) | `catatan/bukti/kria_board/` |
| Bukti simulasi dan sintesis (log ModelSim/xsim, laporan Vivado) | `catatan/bukti/<topik>/` (lihat bagian 3) |
| Bitstream tahap 1 (backbone + head) | `D:\kv_gab\out\yolo_gab.bit` dan `.hwh` (sudah lulus di board) |
| Paket yang diunggah ke board untuk uji tahap 1 | `D:\kv_gab\board\` |
| Uji end-to-end (gambar -> kotak deteksi): kode | `kria/e2e/` (lihat `README.md` di sana) |
| Paket board end-to-end | `D:\kv_e2e\board\` (notebook `uji_end_to_end.ipynb`) |
| Bitstream backbone 640 yang sudah lulus di board | `D:\kv_bb\out\yolo_bb_i8.bit` dan `.hwh` |
| Versi yang sudah di-push ke GitHub (branch `jose-integration`) | `D:\ji\` |

## 2. Branch Git

| Branch | Lokasi kerja | Fungsi |
|---|---|---|
| `jose-integrasi` | `D:\computer-vision-amd-kria` | Branch kerja **lokal**. Gabungan semua branch tim + pekerjaan Jose. **Tidak di-push.** |
| `jose-integration` | `D:\ji` (git worktree) | Branch yang **di-push ke GitHub**. Isi disalin dari folder kerja, lalu commit dan push sendiri. |
| `main` | - | Branch utama tim |
| `danny-head` | - | Head YOLO26n (danrp-here): conv engine, box decode, top-k |
| `marco/neck-fusion` | - | Neck fusion (MarcoYeremia), folder `src/` |
| `marco/integration-test` | - | Head versi Kria + notebook benchmark (yang lulus di board) |
| `building_blocks_backbone_neck` | - | Blok dasar Verilog (nicholaskeandre25): conv, C3k2, C2PSA, SPPF |

## 3. Isi repo (`D:\computer-vision-amd-kria`)

### `catatan/` - dokumentasi dan bukti

| Isi | Fungsi |
|---|---|
| `README.md` | Aturan menulis catatan harian + perbandingan jalur Q16.16 vs INT8 |
| `PETA_FILE.md` | File ini |
| `2026-12-21.md`, `2026-12-22.md` | Catatan harian |
| `laporan/` | PDF laporan progress dan skrip pembuatnya |
| `bukti/backbone_q16/` | Presisi dan sintesis backbone versi Q16.16 (alasan tidak muat) |
| `bukti/backbone_int8/` | Presisi, kalibrasi, sintesis, dan bitstream backbone INT8 |
| `bukti/int8/` | Log ModelSim conv/C3k2/backbone INT8 (bit-exact) |
| `bukti/pipeline_100mhz/` | Sebelum vs sesudah pipeline (timing 100 MHz) |
| `bukti/rom_bobot/` | ROM per bobot vs ROM ber-word lebar (hemat BRAM) |
| `bukti/kria_board/` | Hasil uji nyata di board: backbone (`uji_backbone_int8.*`), head tim (`uji_head_tim_*`), integrasi tahap 1 (`uji_gabungan_tahap1.*`), end-to-end (`uji_end_to_end.*`) |
| `bukti/integrasi/` | Cek muat backbone 320 + head, perbaikan UltraRAM, regresi head, laporan implementasi bitstream tahap 1 (`tahap1_impl_*.rpt`) |
| `bukti/e2e/` | Bukti laptop end-to-end: neck numpy vs PyTorch, akurasi rantai vs float, uji notebook tiruan |

### `rtl/` - desain hardware (Verilog/SystemVerilog)

| Isi | Fungsi | Pembuat |
|---|---|---|
| `rtl/int8/conv_kxk_int8.sv` | Conv INT8 (K1S1, K3S1, K3S2), pipeline, SiLU lewat LUT | Jose |
| `rtl/int8/c3k2_int8.sv` | Blok C3k2 INT8 | Jose |
| `rtl/int8/backbone_l0_l5_int8.sv` | Backbone layer 0-5 INT8 (keluaran P3 dan layer 5) | Jose |
| `rtl/axis/` | Pembungkus AXI-Stream (untuk DMA): `axis_backbone_int8.v`, `axis_pack.v`, `axis_unpack.v`, `axis_conv_kxk.v` | Jose |
| `rtl/conv_kxk.sv`, `rtl/c3k2.sv`, `rtl/backbone_l0_l5.sv`, `rtl/conv3x3_s2.sv` | Jalur Q16.16 (acuan presisi) | Jose |
| `rtl/stream_fifo.sv` | FIFO stream, dipakai C3k2 | Jose |
| `rtl/tahap2/` | Tahap 2 (layer 6-22 di PL): `t2_conv.sv` inti CONV INT8 terprogram (larik 16x16), `t2_elt.sv` ADD + MAXPOOL5, `t2_attn.sv` attention + softmax integer, `t2_mesin.sv` modul puncak (pengurut + AXI4 master + AXI-Lite + memori URAM). `t2_mesin_top.v` pembungkus Verilog untuk block design. Testbench `tb/tahap2/`, skrip `sim/run_sim_t2_*.do` | Jose |
| `rtl/yolo_*.v` | Blok dasar tim: conv, C3k, C3k2, C2PSA, SPPF, attention, SiLU, line buffer | Nicholas |
| `rtl/conv_engine.v`, `det_post.v`, `topk_sorter.v`, `ram_tdp.v`, `yolo26_head_*.v` | Head YOLO26n (AXI-Lite di Kria) | Danny / tim |

### Folder lain di repo

| Folder | Fungsi |
|---|---|
| `tb/`, `tb/int8/` | Testbench simulasi (Q16.16, INT8, AXI-Stream, head) |
| `sim/` | Skrip ModelSim (`.do`). Contoh: `vsim -c -do sim/run_sim_int8.do` |
| `scripts/` | Python: membuat data uji/golden Q16.16, validasi, ekspor ONNX |
| `scripts/int8/` | Python INT8: model integer bit-exact (`ekstrak_uji_int8.py`), kalibrasi (`uji_kalibrasi_int8.py`), uji deteksi, analisis galat |
| `kria/` | Uji di Kria: pembuat data board (`siapkan_data_*.py`), skrip sumber Vivado (`tambah_sumber_*.tcl`), notebook board (`uji_*.ipynb`), `README.md` berisi langkah lengkap |
| `kria/data_bb_i8/` | Bobot `.hex` backbone INT8 (dibaca Vivado saat sintesis) + data uji 640. Dibuat ulang oleh skrip, tidak masuk git |
| `kria/e2e/` | End-to-end: `neck_np.py` (layer 6-22 numpy untuk PS), `rantai.py` (model rantai laptop), `uji_e2e.py` (akurasi), `siapkan_e2e.py` (paket board), `buat_notebook_e2e.py`, `uji_notebook_tiruan.py`. Folder `data/` (bobot neck, cache kalibrasi) dibuat ulang, tidak masuk git |
| `kria/tahap2/` | Uji murni FPGA (tahap 2): `bangun_gabungan_t2.tcl` (build bitstream gabungan), `siapkan_t2_board.py` (paket board), `buat_notebook_t2.py` (membuat `uji_murni_fpga.ipynb`), `uji_notebook_t2_tiruan.py` (uji notebook dengan pynq tiruan) |
| `zybo/` | Persiapan untuk Zybo Z7-10 (proyek, constraint, cek resource) |
| `docs/` | README per bagian (backbone, building blocks, conv3x3, head) |
| `py/` | Python milik head tim: golden model, kuantisasi, cek hasil, pembuat top |
| `src/` | Neck fusion tim (Marco) |
| `testbench/` | Testbench blok dasar tim (Nicholas) |
| `synth/` | Skrip sintesis Yosys milik tim head |
| `v1_reference/` | Versi lama head (acuan) |
| `assets/` | Gambar uji (`gambar_tes.jpeg`) |
| `venv/` | Lingkungan Python (tidak masuk git) |

### File lepas di root repo

`yolo26n.pt` (model), `yolo26n.onnx`, `YOLO26_paper.pdf`, `README.md`, `run_tests.sh` (regresi head tim).

File `*.hex`, `*.npy`, `tb_*.svh`, `vsim.wlf`, `work/`, `.Xil/` di root adalah **hasil generate** dari skrip/simulasi.
Semua diabaikan git dan boleh dihapus kapan saja (bisa dibuat ulang).

## 4. Di luar repo (drive D: dan E:)

| Lokasi | Isi dan fungsi |
|---|---|
| `D:\ji\` | Worktree branch `jose-integration`. Tempat commit dan push ke GitHub. |
| `D:\kv_gab\` | **Integrasi tahap 1 (backbone 320 + head).** `build.tcl` = skrip block design sampai bitstream, `jalan.bat` = menjalankan build, `head_rtl/` = RTL head dengan RAM UltraRAM, `data320/` = data uji backbone 320, `board/` = paket untuk diunggah ke board, `out/` = bitstream hasil, `proj/` = proyek Vivado. |
| `D:\kv_e2e\` | **Uji end-to-end.** `board/` = paket untuk diunggah ke board (bobot neck, program head, gambar uji + golden, notebook) |
| `D:\kv_bb\` | Build bitstream backbone 640 (yang sudah lulus di board). `out/` = `.bit` dan `.hwh`. |
| `D:\kv_uji\` | Proyek uji Vivado lama: simulasi netlist, uji pipeline, uji backbone 640. |
| `D:\kv_data\` | Data: `coco128/` (gambar kalibrasi dan uji), file kalibrasi `kalibrasi_*.npy`, zip kode tim (`tim_integration_test_2bbebf5.zip`). **Yang dipakai bitstream sekarang: `kalibrasi_asim_640_p99.99.npy`.** |
| `E:\amd\2026.1\` | Instalasi Vivado. Disk E **jangan dicabut** saat Vivado berjalan. |
| `D:\intelFPGA\modelsim_ase\` | ModelSim untuk simulasi. |

## 5. Di board Kria (Jupyter, `localhost:9090`)

| Folder | Isi |
|---|---|
| `yolo26_test/` | Folder kelompok kita (folder lain milik kelompok lain, jangan disentuh) |
| `yolo26_test/tim/` | Kode tim (zip `marco/integration-test`), notebook benchmark head, golden head 160/320/640 |
| (folder tempat uji backbone diunggah) | Uji backbone 640: `uji_backbone_int8.ipynb`, `yolo_bb_i8.bit/.hwh`, data `bb_*.npy`, `bb_ref.npz` |
| `yolo26_test/gabungan/` | bitstream gabungan + paket dari `D:\kv_gab\board\` |
| `yolo26_test/e2e/` | paket dari `D:\kv_e2e\board\` (bitstream tetap dari `../gabungan/`) |

Backup seluruh `yolo26_test` sudah diunduh ke laptop (`yolo26_test_backup.zip`).
