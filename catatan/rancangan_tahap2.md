# Rancangan tahap 2: layer 6-22 YOLO26n di PL (KV260, input 320)

Tujuan: seluruh perhitungan YOLO26n di FPGA. Sekarang layer 6-22 (sisa backbone + neck, termasuk C2PSA)
masih numpy float di ARM: 221 ms dari 318 ms per frame.

## 1. Model integer (selesai, laptop)

`scripts/int8/neck_int8.py`, diuji dengan `kria/e2e/uji_neck_int8.py` (bukti: `bukti/tahap2/`).
Aturan kuantisasi sama dengan backbone L0-L5: bobot simetris per saluran, aktivasi asimetris per tensor
(zero point dilipat ke bias), SiLU lewat LUT 256. Kalibrasi rentang: maksimum dari 32 gambar coco128.

Akurasi, 97 gambar uji, acuan YOLO26n float cabang one2one, conf > 0,25:

| Jalur | Recall | Presisi | F1 |
|---|---|---|---|
| Neck float + head float | 92,2% | 95,3% | 93,7 |
| **Neck INT8 + head float** | 89,6% | 95,8% | **92,6** |
| Board sekarang (neck float di ARM + head INT8 tim) | 87,9% | 86,3% | 87,1 |
| **Neck INT8 + head INT8 tim (= semua di FPGA)** | 85,7% | 86,5% | **86,1** |

Neck INT8 hanya menurunkan F1 sekitar 1 poin. Galat terbesar tetap di head INT8 (lihat catatan 2026-12-23).

Program L6-22 = 95 operasi:

| Operasi | Jumlah | Isi |
|---|---|---|
| CONV | 70 | 1x1 (206 M MAC), 3x3 s1 (89 M), 3x3 s2 (59 M), depthwise 3x3 (0,2 M). Concat = beberapa segmen masukan conv 1x1 (skala segmen dilipat ke bobot), jadi tanpa operasi terpisah |
| ADD | 18 | Residual Bottleneck/SPPF/PSABlock: dua masukan, dua pengali, satu geser |
| MAXPOOL5 | 3 | SPPF, int8 langsung, padding -128 |
| UPSAMPLE2 | 2 | Nearest 2x, cukup pola alamat |
| ATTN | 2 | C2PSA (L10) dan PSABlock di L22: 2 head, N = 100 posisi, key_dim 32, head_dim 64. Softmax integer: maks per baris, exp lewat LUT 256 (langkah 1/16 logit), satu pembagian per baris, probabilitas u15 |

Total 354 M MAC, bobot 2,03 MB, semua jumlah saluran kelipatan 16. Keluaran L16/L19/L22 langsung dalam
skala masukan head tim (simetris), jadi head tidak perlu diubah.

## 2. Arsitektur yang diusulkan: mesin INT8 terprogram

Desain streaming per layer seperti L0-L5 tidak mungkin: LUT tahap 1 sudah 81%, BRAM 87%. Bobot 16,2 Mbit
juga tidak muat on-chip (sisa URAM sekitar 9 Mbit). Jadi satu mesin menjalankan 95 operasi bergantian:

```
DDR (bobot 2 MB, L4/L5 dari backbone, P3/P4/P5 keluar)
   |  AXI master (baca bobot per ubin, baca/tulis aktivasi)
   v
[pengurut program] -> [larik MAC 16 kanal masuk x 16 kanal keluar, INT8, DSP48E2]
                       -> requant (M, SH per saluran) -> LUT 256 -> tulis aktivasi
[URAM aktivasi: buffer kerja + tensor skip]    [unit ADD / MAXPOOL / alamat upsample]
[unit attention kecil: QK, softmax integer, AV]
```

- Larik 16x16 = 256 MAC per siklus (256 DSP dari 1.154 yang masih bebas). Ideal 1,4 juta siklus = 14 ms
  di 100 MHz; perkiraan nyata 20-30 ms dengan overhead. Bandingkan ARM sekarang 221 ms.
- Bobot diambil dari DDR per ubin 16 saluran keluaran (maks 16 x 128 x 9 = 18 KB), double buffer di BRAM.
- Aktivasi dalam URAM, 16 kanal per word 128 bit (format sama dengan head tim). Tensor terbesar
  40x40x256 = 400 KB (masukan L16 setelah concat); tensor skip L4, L6, L10, L13 disimpan sampai dipakai.
- Attention: MAC kecil (sekitar 4 M MAC total), unit terpisah 16 MAC per siklus cukup (< 3 ms).
- Program (urutan operasi, alamat, M/SH, bias, LUT) dibuat otomatis dari `neck_int8.py` dan dimuat saat
  runtime. Kalibrasi ulang tidak perlu build ulang bitstream.

Anggaran sumber daya (perkiraan, harus diverifikasi sintesis): sisa setelah tahap 1 sekitar 22 ribu LUT,
18 BRAM36, 32 URAM, 1.154 DSP. Risiko utama: LUT. Cadangan bila tidak muat: larik 8x16 (128 MAC per
siklus, sekitar 2x lebih lambat), atau mengurangi pemborosan line buffer backbone (lebar 1024 bit,
kedalaman 80-160).

## 3. Sambungan dengan blok yang sudah ada

- Backbone (tahap 1, tidak diubah): P3 (L4) dan L5 sudah ditulis ke DDR lewat DMA. Mesin tahap 2
  membacanya dari DDR.
- Head tim (tidak diubah): masukan head ditulis lewat AXI-Lite. Langkah pertama: mesin menulis P3/P4/P5
  ke DDR, lalu PS menyalinnya ke RAM aktivasi head (hanya pemindahan data 179 KB, perhitungan tetap di PL).
  Sambungan langsung mesin ke RAM head butuh perubahan di head, jadi harus disepakati tim.

## 4. Urutan kerja

1. Golden per operasi + generator program dari `neck_int8.py` (bit-exact). **Selesai**: `scripts/int8/prog_neck.py`
   (format instruksi, image DDR, alokasi URAM, eksekutor acuan) dan `kria/e2e/buat_program_neck.py` (data uji RTL).
   99 instruksi; eksekutor yang hanya membaca image terenkode = golden 93/93 operasi, image masukan head sama.
   Puncak memori aktivasi 24.000 word x 128 bit = 375 KB (sekitar 12 URAM). Image DDR 2,06 MB
   (program 12,7 KB, par 53 KB, LUT 18 KB, bobot 2,03 MB). Bukti: `bukti/tahap2/program_neck_*`.
2. RTL inti CONV (1x1, 3x3 s1/s2, depthwise) + requant + LUT, testbench ModelSim per layer asli.
   **Selesai**: `rtl/tahap2/t2_conv.sv` (larik MAC sistolik 16x16, bobot per tile 16 oc di 16 bank LUTRAM,
   4 unit requant bergiliran, LUT SiLU 256 per oc), `tb/tahap2/tb_t2_conv.sv`, `sim/run_sim_t2_conv.do`,
   data uji dari `kria/e2e/siapkan_uji_rtl_t2.py`. ModelSim: 70/70 CONV bit-exact (aliran bobot diberi
   jeda acak 20%), total 1.588.002 siklus = 15,9 ms @ 100 MHz (ideal 1.383.203, efisiensi sekitar 87%).
   Sintesis OOC xck26 @ 100 MHz: LUT 11.054 (logika 6.208, LUTRAM 4.736), FF 5.871, DSP 288, BRAM/URAM 0,
   WNS +5,26 ns. Sintesis pertama tanpa `use_dsp` memakai 24.754 LUT (MAC dipetakan ke fabric).
   Bukti: `bukti/tahap2/modelsim_t2_conv_semua.log`, `bukti/tahap2/sintesis_t2_conv_*`.
   Catatan sumber daya: setelah tahap 1 tersisa sekitar 22 ribu LUT, jadi untuk langkah 3-5 tinggal sekitar
   11 ribu LUT. Cadangan penghematan: bank bobot pindah ke BRAM (16 x RAMB36), atau larik 16x8.
3. ADD, MAXPOOL5, upsample (alamat), concat (segmen).
   **Selesai**: `rtl/tahap2/t2_elt.sv` (antarmuka memori sama dengan `t2_conv`), `tb/tahap2/tb_t2_elt.sv`,
   `sim/run_sim_t2_elt.do`. Upsample dan concat tidak butuh unit sendiri: CONV membaca beberapa ref dan bit
   `up` (sudah teruji di 70/70 CONV); split saluran lewat `coff` (dipakai juga oleh ADD L10/L22).
   ADD: 2 baca per word, requant 8 lajur per siklus (2 siklus per word). MAXPOOL5: 25 baca per word.
   ModelSim: 21/21 instruksi bit-exact (18 ADD + 3 MAXPOOL5), total 92.255 siklus = 0,92 ms
   (MAXPOOL5 60 ribu siklus; bisa dipercepat dengan max terpisah baris/kolom bila perlu).
   Sintesis OOC: LUT 2.260, FF 1.686, DSP 22, WNS +5,29 ns. Bukti: `bukti/tahap2/*t2_elt*`.
   Total CONV + elemen: sekitar 13,3 ribu LUT, sisa sekitar 8,7 ribu untuk attention, pengurut, dan AXI.
4. Unit attention + softmax integer.
   **Selesai**: `rtl/tahap2/t2_attn.sv`, `tb/tahap2/tb_t2_attn.sv`, `sim/run_sim_t2_attn.do`. Per kepala dan
   per baris query: muat q, S = q.k (16 DSP + pohon penjumlah, sekaligus catat maksimum), e = EXP_LUT (ROM 256),
   R lewat pembagi berurutan 32 siklus, o = sum v.p (16 DSP MAC), requant serial 1 lajur per siklus.
   Penyangga S/e 256 word (setengah BRAM). ModelSim: 8/8 ATTN bit-exact (L10 dan L22, 4 gambar:
   gambar_tes + 3 gambar coco128), 150.625 siklus per ATTN = 1,5 ms (dua ATTN 3,0 ms).
   Sintesis OOC: LUT 1.807, FF 1.658, DSP 39, BRAM 0,5, WNS +6,28 ns. Bukti: `bukti/tahap2/*t2_attn*`.
   Total tiga unit: sekitar 15,1 ribu LUT, sisa sekitar 6,9 ribu untuk pengurut dan AXI.
   Waktu total perkiraan L6-22: CONV 15,9 + elemen 0,9 + attention 3,0 = sekitar 19,8 ms (belum termasuk
   aliran bobot DDR dan LOAD/STORE).
5. Pengurut program + AXI master (bobot/aktivasi DDR) + AXI-Lite kontrol.
   **Selesai**: `rtl/tahap2/t2_mesin.sv` (modul puncak, port vektor biasa). Pengurut: ambil instruksi (8 beat)
   -> dekode -> CONV / ADD-MAXPOOL5 / ATTN / LOAD / STORE -> sampai END. AXI4 master 128 bit (burst INCR
   maks 16 beat, tidak melewati 4 KB, maks 8 burst baca tertunda; STORE lewat FIFO 16 word). Memori aktivasi
   `t2_mem` 24.576 x 128 bit (URAM), latensi baca 3. Peta AXI-Lite:
   | Offset | Isi |
   |---|---|
   | 0x00 | tulis bit0 = start; baca = status |
   | 0x04 | status: bit0 sibuk, bit1 selesai (lengket), bit2 galat AXI |
   | 0x08 / 0x0C | IMG_BASE lo / hi (alamat image program di DDR) |
   | 0x10 / 0x14, 0x18 / 0x1C, 0x20 / 0x24 | REG0 (L4), REG1 (L5), REG2 (image head), lo / hi |
   | 0x28 - 0x38 | siklus total, CONV, ADD/MAXPOOL5, ATTN, lain (ambil instruksi, LOAD, STORE) |
   | 0x3C | PC terakhir |
   Sintesis OOC seluruh mesin: LUT 16.532 (pengurut+AXI 1.205, CONV 11.294, elemen 2.250, attention 1.782),
   FF 10.744, DSP 355, URAM 12, BRAM 0,5, WNS +2,95 ns @ 100 MHz. Bukti: `bukti/tahap2/sintesis_t2_mesin_*`.
6. Simulasi L6-22 penuh vs golden (bit-exact).
   **Selesai**: `tb/tahap2/tb_t2_mesin.sv`, `sim/run_sim_t2_mesin.do` (data dari `buat_program_neck.py`).
   Model DDR AXI dengan ready/valid acak (cek burst 4 KB, WLAST, WSTRB), program diberi lewat AXI-Lite.
   gambar_tes, DDR siap 75%: image head 11.200/11.200 word sama, galat protokol 0, 99 instruksi,
   2.032.801 siklus = 20,33 ms @ 100 MHz (CONV 16,0, elemen 0,9, ATTN 3,0, ambil instruksi/LOAD/STORE 0,4).
   Gambar coco128 000000000650, DDR hanya siap 40%: juga 11.200/11.200 sama, 22,17 ms (aliran bobot melambat).
   Bukti: `bukti/tahap2/modelsim_t2_mesin_*.log`.
7. Sintesis/implementasi bersama backbone + head (cek LUT/BRAM/timing 100 MHz). **Selesai**:
   `kria/tahap2/bangun_gabungan_t2.tcl` (blok desain tahap 1 + `yolo_t2` lewat pembungkus `rtl/tahap2/t2_mesin_top.v`,
   AXI-Lite di 0xA102_0000, AXI4 master ke DDR lewat HP1 128 bit). Setelah routing: LUT 113.151 (96,6%),
   BRAM 126 (87,5%), URAM 44, DSP 449; WNS +0,150 ns, WHS +0,010 ns @ 100 MHz, 0 error routing, daya 4,40 W.
   `yolo_t2` 16.340 LUT, backbone 78.108, head 10.994. Bukti `bukti/tahap2/impl_gabungan_t2_*.txt`.
   Chip hampir penuh: penambahan logika berikutnya butuh L0-L5 dipindah ke mesin.
8. Uji board: gambar -> deteksi, semua perhitungan di PL, dibandingkan dengan model integer. **Selesai** (KV260, `uji_murni_fpga.ipynb`):
   7/7 gambar bit-exact di semua tahap (pra-proses, backbone, layer 6-22, head) terhadap model integer laptop.
   Mesin tahap 2 di board: sekitar 1.994.700 siklus = 19,95 ms @ 100 MHz (CONV 15,66, ADD/MAXPOOL 0,92, ATTN 3,02,
   lain 0,35), cocok dengan simulasi. Waktu per frame: pra 17,0 ms, backbone 9,4 ms, layer 6-22 20,1 ms
   (sebelumnya 221 ms di ARM), salin image head 3,5 ms, head 60,3 ms, total sekitar 110 ms (~9 fps);
   ulang 20 frame termasuk overhead Python 146,6 ms (~6,8 fps). Bukti `bukti/tahap2/board_murni_fpga.txt`
   dan `bukti/tahap2/board_t2_*.png`.
