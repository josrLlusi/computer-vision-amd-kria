# Target Zybo Z7-10 (Zynq XC7Z010)

Board yang tersedia untuk pengujian adalah Zybo Z7-10, bukan Kria K26 seperti asumsi
desain awal. Chip-nya jauh lebih kecil:

| Sumber daya | XC7Z010 (Zybo Z7-10) | XCK26 (Kria) |
|---|---|---|
| LUT | 17.600 | 117.120 |
| DSP | 80 | 1.248 |
| Block RAM | 60 x 36 Kb (2,1 Mbit) | 144 x 36 Kb + 64 URAM |

Bobot YOLO26n dalam INT8 sudah sekitar 20,6 Mbit, jadi di Zybo bobot dan aktivasi
harus dibaca dari DDR, dan desain perlu satu engine konvolusi yang dipakai bergantian.

## Persiapan Vivado

1. Device Zynq-7000: Start Menu -> AMD Adaptive SoC and FPGA Tools ->
   Add Design Tools or Devices -> SoCs -> centang Zynq-7000.
2. Board files Digilent:
   ```
   git clone https://github.com/Digilent/vivado-boards D:\vivado-boards
   ```
   lalu di `%APPDATA%\Xilinx\Vivado\Vivado_init.tcl`:
   ```tcl
   set_param board.repoPaths [list "D:/vivado-boards/new/board_files"]
   ```
3. Cek di Tcl Console: `get_parts xc7z010clg400-1` dan `get_board_parts *zybo-z7-10*`.

## Isi folder

| File | Fungsi |
|---|---|
| `constraints/Zybo-Z7-Master.xdc` | Constraint pin resmi Digilent (semua baris masih dikomentari) |
| `create_project.tcl` | Membuat project Vivado untuk Zybo Z7-10 |
| `cek_resource.tcl` | Sintesis out-of-context untuk melihat pemakaian LUT/DSP/BRAM di suatu part |

Semua perintah dijalankan dari root repo:

```
vivado -mode batch -source zybo/create_project.tcl
vivado -mode batch -source zybo/cek_resource.tcl -tclargs xc7z010clg400-1 l0
```

`cek_resource.tcl` membaca bobot `.hex` di root, jadi jalankan
`scripts/ekstrak_uji_backbone.py` terlebih dahulu.
