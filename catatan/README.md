# Catatan progres

Bingung suatu file ada di mana? Lihat [PETA_FILE.md](PETA_FILE.md).

Satu file per hari kerja, nama `YYYY-MM-DD.md`. Isi tiap file:

1. **Dikerjakan**: apa yang dibuat atau diubah, dengan nama file.
2. **Hasil**: angka yang terukur (simulasi, sintesis, akurasi) dan cara mendapatkannya.
3. **Temuan**: masalah yang ditemukan, beserta buktinya.
4. **Berikutnya**: langkah selanjutnya.

Tulis hanya yang benar-benar dijalankan. Kalau sesuatu belum diuji, tulis "belum diuji".

## Daftar catatan

| Tanggal | Ringkasan |
|---|---|
| [2026-12-21](2026-12-21.md) | Jalur INT8 pertama (conv bit-exact), pembungkus AXI-Stream, persiapan Zybo, studi INT8, temuan integrasi |
| [2026-12-22](2026-12-22.md) | Kalibrasi tetap, skala asimetris, PDF progress, uji backbone dan head di board, cek muat + UltraRAM |
| [2026-12-23](2026-12-23.md) | Integrasi tahap 1 lulus bit-exact di board; rantai end-to-end (gambar -> deteksi) disiapkan dan diuji di laptop |

## Dua jalur desain

| | Jalur Q16.16 | Jalur INT8 |
|---|---|---|
| RTL | `rtl/conv_kxk.sv`, `rtl/c3k2.sv`, `rtl/backbone_l0_l5.sv` | `rtl/int8/conv_kxk_int8.sv` |
| Testbench | `tb/tb_backbone.sv` | `tb/int8/tb_conv_int8.sv` |
| Data uji dan golden | `scripts/ekstrak_uji_backbone.py` | `scripts/int8/ekstrak_uji_int8.py` |
| Simulasi | `sim/run_sim_backbone.do` | `sim/run_sim_int8.do` |
| Format | 32-bit, 16 bit pecahan | 8-bit + skala per layer/saluran |
| Kegunaan | Referensi presisi tinggi | Desain yang muat di FPGA kecil |

Jalur Q16.16 tetap di lokasi lama karena dipakai integrasi tim (`yolo_top.sv`).
