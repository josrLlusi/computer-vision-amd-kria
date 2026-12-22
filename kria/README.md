# Uji di Kria KV260 (PYNQ)

Uji pertama di board: layer 0 YOLO26n (Conv 3x3/2, 3 -> 16 saluran, Q16.16)
lewat AXI DMA. Hasil dari FPGA dibandingkan bit-exact dengan golden dari Python.

```
DDR --AXI DMA MM2S--> axis_l0_top (layer 0) --AXI DMA S2MM--> DDR
       3 word/piksel                          16 word/piksel, TLAST di akhir frame
```

## File

| File | Isi |
|---|---|
| `siapkan_data_l0.py` | Membuat bobot `.hex` (untuk Vivado) dan `l0_input/gold/ref.npy` (untuk board) di `kria/data/` |
| `tambah_sumber.tcl` | Menambahkan RTL dan pembungkus `axis_l0_top` ke proyek Vivado yang sedang terbuka |
| `uji_l0.ipynb` | Notebook PYNQ: muat overlay, kirim data lewat DMA, cek hasil |

`kria/data/` dan `kria/gen/` dibuat otomatis dan tidak masuk git.

## Langkah

1. **Data** (dari root repo, butuh `yolo26n.pt`):
   ```
   python kria/siapkan_data_l0.py --size 640
   ```
2. **Vivado** (proyek KV260 sudah terbuka, board part `kv260_som`). Di Tcl Console:
   ```
   set IMG 640
   source D:/computer-vision-amd-kria/kria/tambah_sumber.tcl
   ```
   `IMG` harus sama dengan `--size` di langkah 1.
3. **Block design**:
   - Zynq UltraScale+ MPSoC (Run Block Automation, apply board preset).
     Aktifkan M_AXI_HPM0_FPD dan S_AXI_HP0_FPD, pl_clk0 100 MHz.
   - AXI Direct Memory Access: Scatter Gather **mati**, Width of Buffer Length Register **26**,
     lebar stream dan memory map 32 bit.
   - Klik kanan di diagram, **Add Module**, pilih `axis_l0_top`.
   - Sambungkan `axi_dma_0/M_AXIS_MM2S` ke `axis_l0_top/s_axis`, dan `axis_l0_top/m_axis` ke `axi_dma_0/S_AXIS_S2MM`.
   - `aclk` ke `pl_clk0`, `aresetn` ke `peripheral_aresetn`.
   - Run Connection Automation untuk S_AXI_LITE, M_AXI_MM2S, M_AXI_S2MM.
   - Validate, Create HDL Wrapper, Generate Bitstream.
4. **Ambil hasil**: file `.bit` (folder `impl_1`) dan `.hwh` (`<proyek>.gen/sources_1/bd/<bd>/hw_handoff/`).
   Ganti nama keduanya menjadi `yolo_l0.bit` dan `yolo_l0.hwh`.
5. **Board**: lewat Jupyter (`localhost:9090`), unggah `yolo_l0.bit`, `yolo_l0.hwh`,
   `kria/data/l0_*.npy`, dan `uji_l0.ipynb` ke satu folder, lalu jalankan semua sel.
   Hasil yang diharapkan: `mismatch 0`, `STATUS: LULUS`.

## Uji 2: backbone L0-L5 INT8

Backbone YOLO26n layer 0..5 dalam INT8 (`rtl/int8/backbone_l0_l5_int8.sv`) dengan dua keluaran:
P3 (layer 4, ke neck) dan layer 5.

```
DDR --DMA0 MM2S--> axis_bb_i8_top --DMA0 S2MM--> DDR   P3 80x80x128 (32 word/piksel)
     1 word/piksel (R,G,B int8)  \--DMA1 S2MM--> DDR   L5 40x40x128 (32 word/piksel)
```

| File | Isi |
|---|---|
| `siapkan_data_backbone_int8.py` | 72 file bobot `.hex` (termasuk `*.pad.hex`) + `bb_input.npy`, `bb_gold_p3.npy`, `bb_gold_l5.npy`, `bb_ref.npz` di `kria/data_bb_i8/` |
| `tambah_sumber_backbone_int8.tcl` | Menambahkan RTL dan pembungkus `axis_bb_i8_top` ke proyek Vivado |
| `uji_backbone_int8.ipynb` | Notebook PYNQ: dua DMA, cek bit-exact P3 dan L5, waktu per frame |

Langkah sama dengan uji 1, dengan perbedaan:
1. `python kria/siapkan_data_backbone_int8.py --size 640`
2. `set IMG 640; source D:/computer-vision-amd-kria/kria/tambah_sumber_backbone_int8.tcl`
3. Block design memakai **dua** AXI DMA: `axi_dma_0` (MM2S + S2MM) dan `axi_dma_1`
   (Enable Read Channel **mati**, hanya S2MM). Sambungan:
   `axi_dma_0/M_AXIS_MM2S -> s_axis`, `m_axis_p3 -> axi_dma_0/S_AXIS_S2MM`,
   `m_axis_l5 -> axi_dma_1/S_AXIS_S2MM`. Kedua DMA ke S_AXI_HP0_FPD dan HPM0_FPD.
4. Ganti nama hasil menjadi `yolo_bb_i8.bit` dan `yolo_bb_i8.hwh`, unggah bersama isi
   `kria/data_bb_i8/*.npy`, `bb_ref.npz`, dan `uji_backbone_int8.ipynb`.

Simulasi sebelum ke board: `vsim -c -do sim/run_sim_axis_int8.do` (data dari
`scripts/int8/ekstrak_uji_int8.py --mode chain`).

## Catatan

- Di Windows, simpan proyek Vivado di path pendek (misalnya `D:\kv260\`). Path yang panjang
  membuat sintesis IP interconnect gagal ("Path length exceeds 260-Byte").
- Sintesis banyak IP sekaligus butuh RAM besar; kalau Vivado kehabisan memori, kurangi jumlah job
  (Generate Bitstream -> Number of jobs: 2).
- Jangan matikan atau reboot Kria dari Jupyter; board dipakai bersama dari jarak jauh.
- Bila sel DMA tidak selesai (menunggu terus), restart kernel lalu muat ulang overlay.
- Ukuran DMA maksimum 2^26 byte per transfer; untuk 640x640 masukan 4,9 MB dan keluaran 6,6 MB.
