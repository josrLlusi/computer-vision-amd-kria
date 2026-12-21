# Panduan Lengkap Step-by-Step Vivado: YOLO26 Detection Head di AMD Kria K26C SOM

Panduan ini memandu kamu **dari nol sampai `Generate Bitstream` (`.bit` + `.hwh`)** untuk menjalankan akselerator **YOLO26n Detection Head (INT8, NMS-free, 80 kelas COCO)** pada **AMD Kria K26C SOM** (dipakai di **KV260 Vision AI Starter Kit** dan **KR260 Robotics Starter Kit**).

> [!IMPORTANT]
> **Pahami arsitektur repositori ini sebelum mulai!**
> Di dalam folder kerja ini ada dua kelompok RTL:
> 1. **Akselerator siap-Kria (yang kita build sekarang):** `yolo26_head_kria_top.v` (`AXI4-Lite` + `conv_engine` + `det_post` + `topk_sorter` + `ram_tdp`). Sudah **terverifikasi bit-exact** terhadap bobot pretrained `yolo26n.pt` (COCO 80 kelas) pada resolusi `160×160` (`phase_2b/`) dan `LANES=4/8/16` (`phase_3a/`).
> 2. **Blok eksperimental / historis (JANGAN ditambahkan ke build ini):**
>    - `v1_reference/rtl/` → **nama modul duplikat** (`conv_engine`, `det_post`, `topk_sorter`) — akan menyebabkan error/konflik di Vivado!
>    - `rtl/yolo_*.v` dan `rtl/*.sv` → blok Backbone/Neck Q8.8 & Q16.16 terpisah, **bukan** bagian dari `yolo26_head_kria_top`.
>
> Untuk sistem ini, **Backbone + Neck** dijalankan di software (PS ARM / host Python), sedangkan **Detection Head (24 layer Conv/DWConv + SiLU LUT + Requant + Box Decode + Sigmoid + Top-K Sorter NMS-free)** dijalankan di **FPGA fabric (PL)**.

---

## Ringkasan Spesifikasi Target (AMD Kria K26C SOM)

Berdasarkan datasheet resmi AMD **DS987** (*Kria K26 System-on-Module*):

| Parameter | Nilai |
| :--- | :--- |
| **Part Number (Commercial K26C)** | `xck26-sfvc784-2LV-c` |
| **System Logic Cells** | ~256K |
| **CLB LUTs (6-input)** | 117,120 |
| **CLB Flip-Flops (FFs)** | 234,240 |
| **Block RAM (36 Kb / RAMB36E2)** | 144 blok (5.1 Mb, setara 288 RAMB18) |
| **UltraRAM (288 Kb / URAM288)** | 64 blok (18.4 Mb) |
| **DSP48E2 Slices** | 1,248 |
| **Top Module RTL** | `yolo26_head_kria_top` (`LANES=16`, `K=100`, `D_ACT=37700`) |
| **Resolusi yang muat di top default** | **`160×160`** (`ACT=9,425`) dan **`320×320`** (`ACT=37,700`) ✅ (`640×640` butuh `D_ACT=150,800` ❌) |
| **Versi Vivado terdeteksi di laptop** | `D:\Xilinx\2026.1\Vivado` |

> [!TIP]
> Estimasi cepat sebelum Vivado dari Yosys (`synth/profiles.txt`, family `xcup`) untuk `yolo26_head_kria_top` (`LANES=16, K=100`):
> **~18,055 LUT (15.4%)**, **~8,034 FF (3.4%)**, **40 DSP (3.2%)**, **~56.5 BRAM36eq (39.2%)**, **36 URAM (56.2%)**.
> Artinya desain ini **sangat lega** di Kria K26C! Angka resmi nanti tetap ambil dari laporan **Vivado post-implementation**.

---

## Peta Alur Pengerjaan (Vivado Flow)

```mermaid
flowchart LR
    A["1. Create Project\nxck26-sfvc784-2LV-c"] --> B["2. Add 7 RTL Sources\n(yolo26_head_kria_top)"]
    B --> C["3. Create Block Design\nPS + AXI4-Lite + RTL"]
    C --> D["4. Address Editor\n0xA000_0000 (16M/8M)"]
    D --> E["5. Create HDL Wrapper\n& XDC Constraint"]
    E --> F["6. Synthesis\nCek URAM/BRAM/DSP"]
    F --> G["7. Implementation\nCek WNS/Power/Area"]
    G --> H["8. Generate Bitstream\nExport .bit + .hwh"]
```

---

## Langkah 1 — Membuat Project Baru di Vivado

1. Buka **Vivado** (mis. dari `D:\Xilinx\2026.1\Vivado`).
2. Klik **Create Project** → **Next**.
3. Isi:
   - **Project name:** `yolo26_kria_k26c`
   - **Project location:** misalnya `D:\ITB\Kuliah\Project\computer-vision-amd-kria\vivado_proj` *(hindari spasi di path folder!)*
   - Centang **Create project subdirectory** → **Next**.
4. Pilih **RTL Project**.
   - **Jangan** centang *Do not specify sources at this time* (atau boleh centang lalu add di Langkah 2 — sama saja).
5. **Default Part:**
   - **Opsi A (Paling akurat untuk K26C SOM):** Tab **Parts** → ketik di search box: `xck26-sfvc784-2LV-c` → klik baris tersebut → **Next**.
   - **Opsi B (Jika kamu pakai carrier board KV260/KR260):** Tab **Boards** → cari `Kria KV260 Vision AI Starter Kit` atau `Kria KR260 Robotics Starter Kit` *(board file otomatis memilih `xck26-sfvc784-2LV-c` sekaligus preset PS DDR4/MIO/UART yang benar!)*.
   - Klik **Finish**.

> [!NOTE]
> Jika kamu memakai **Kria KV260 / KR260** dan board file belum muncul di tab Boards, klik tombol **Refresh** di bagian atas tab Boards (butuh internet) atau gunakan Opsi A (`Parts`).

---

## Langkah 2 — Add Design Sources (Hanya 7 File RTL!)

1. Di panel **Sources** (kiri atas), klik ikon **`+`** (*Add Sources*).
2. Pilih **Add or create design sources** → **Next**.
3. Klik **Add Files**, masuk ke folder `d:\ITB\Kuliah\Project\computer-vision-amd-kria\rtl\`, lalu pilih **TEPAT 7 file berikut** (tahan `Ctrl` sambil klik):
   1. `ram_tdp.v` — RAM True Dual-Port (`BRAM` untuk bobot/param/LUT/box/out + `UltraRAM` untuk aktivasi besar)
   2. `topk_sorter.v` — Parallel Top-K insertion sorter (pengganti NMS!)
   3. `conv_engine.v` — Pipeline MAC 16-lane INT8 + Requantizer + SiLU LUT reader
   4. `det_post.v` — Decode box jarak ke sudut `x1,y1,x2,y2`, Sigmoid LUT, 2-stage Top-K
   5. `yolo26_head_core.v` — Integrasi `conv_engine` + `det_post` + seluruh RAM + `hostmux` 32-bit
   6. `yolo26_head_axil.v` — Wrapper slave **AXI4-Lite** + register map + interrupt `irq`
   7. `yolo26_head_kria_top.v` — **Top module** dengan parameter tetap untuk Kria K26C (`LANES=16, K=100, D_ACT=37700`)
4. **Tips:** Jangan centang *Copy sources into project* jika kamu ingin Vivado langsung membaca file asli di `rtl/` (sehingga jika kamu edit RTL atau regenerate `make_top.py`, Vivado otomatis update). Klik **Finish**.
5. Pastikan Vivado selesai melakukan *Scanning sources / Updating hierarchy*. Di **Design Sources**, `yolo26_head_kria_top` harus muncul dengan hierarki:
   ```
   yolo26_head_kria_top
    └── u_head (yolo26_head_axil)
         └── u_core (yolo26_head_core)
              ├── hm0..hm5 (hostmux)
              ├── u_prog, u_par, u_wgt, u_lut, u_sig, u_box, u_out (ram_tdp)
              ├── u_act (ram_tdp_act)
              ├── u_eng (conv_engine)
              └── u_post (det_post)
                   ├── u_s1 (topk_sorter)
                   └── u_s2 (topk_sorter)
   ```
   Jika muncul file berlabel `?` (*syntax error / missing file*), cek ulang apakah ada file dari 7 daftar di atas yang terlewat.

### (Opsional) Menambahkan Testbench untuk Simulasi AXI4-Lite
Jika kamu ingin verifikasi simulasi di Vivado Simulator (`xsim`) sebelum build:
1. Klik **`+`** (*Add Sources*) → **Add or create simulation sources** → **Next**.
2. Add file `tb/tb_axil.v` (untuk simulasi protokol AXI4-Lite) atau `tb/tb_head.v` (untuk simulasi direct-RAM).
3. Copy file HEX dari `phase_2a/golden/160/` (`prog.hex`, `par.hex`, `wgt.hex`, `lut.hex`, `sig.hex`, `act_init.hex`) ke folder simulasi, atau gunakan `phase_2b/` sebagai pembanding (`1,375,049` siklus, `0 error`).

---

## Langkah 3 — Create Block Design (`yolo26_kria_bd`)

Di sinilah kita menghubungkan prosesor **ARM Cortex-A53 (PS)** di Kria K26C ke akselerator **YOLO26 Head (PL)** melalui bus **AXI4-Lite**!

1. Di panel **Flow Navigator** (kiri), klik **IP INTEGRATOR** → **Create Block Design**.
2. Isi **Design name:** `yolo26_kria_bd` → klik **OK**.

### 3.1 Tambahkan Zynq UltraScale+ MPSoC (Processing System)
1. Di kanvas Diagram, klik ikon **`+`** (*Add IP*).
2. Cari **`Zynq UltraScale+ MPSoC`** → tekan `Enter`.
3. Klik link hijau **Run Block Automation** di banner atas kanvas.
4. Pastikan **Apply Board Preset** tercentang *(jika pakai Board KV260/KR260)* → klik **OK**.

### 3.2 Konfigurasi PS (Clock, AXI Master, Interrupt)
Double-click blok **`zynq_ultra_ps_e_0`** untuk membuka jendela konfigurasi:
1. **PS-PL Configuration** → **PS-PL Interfaces** → **Master Interface**:
   - Centang **`AXI HPM0 FPD`** → set **AXI HPM0 FPD Data Width** = **`32`** *(boleh juga 128, karena AXI SmartConnect/Interconnect otomatis konversi lebar ke 32-bit AXI4-Lite, tetapi 32 membuat routing lebih ringkas!)*.
   - **Matikan** `AXI HPM1 FPD` jika tidak dipakai (hemat resource).
2. **Clock Configuration** → **Output Clocks** → **Low Power Domain Clocks** → **PL Fabric Clocks**:
   - Centang **`PL0`** (`pl_clk0`).
   - **Frekuensi awal yang disarankan:** **`100 MHz`** (paling aman untuk *timing closure* pertama kali!).
   - Setelah build 100 MHz berhasil & `WNS > 0`, kamu bisa naikkan ke **`150 MHz`** atau **`200 MHz`** (seperti target di `kria/vivado_synth.tcl`) untuk FPS lebih tinggi!
3. **(Opsional) Interrupts**:
   - **PS-PL Configuration** → **General** → **Interrupts** → **PL to PS** → centang **`IRQ0[0-7]`** jika ingin menghubungkan pin `irq` dari `yolo26_head_kria_top`. *(Driver `kria/kria_host.py` saat ini memakai **polling** register `STATUS` bit-1, jadi `irq` tidak wajib untuk pengujian awal, tapi sangat baik dihubungkan untuk ekspansi).*
4. Klik **OK**.

### 3.3 Tambahkan Modul RTL `yolo26_head_kria_top` ke Block Design
1. Klik kanan di area kosong kanvas Diagram → pilih **Add Module...**
2. Pilih **`yolo26_head_kria_top`** → klik **OK**.
3. Vivado akan menampilkan blok `yolo26_head_kria_top_0` dengan port:
   - `s_axi` (bus AXI4-Lite slave — otomatis dikenali!)
   - `aclk`
   - `aresetn`
   - `irq`

> [!TIP]
> **Kenapa pakai "Add Module" bukan "Create and Package New IP"?**
> *Add Module* (Module Reference) jauh lebih cepat untuk iterasi kuliah/riset karena tidak perlu mengemas IP ulang setiap kali kamu mengubah file Verilog — cukup *Refresh Modules* di banner kuning!

### 3.4 Hubungkan Semua Sinyal (Run Connection Automation)
1. Klik link hijau **Run Connection Automation** di banner atas.
2. Centang **`All Automation`** (biasanya mencakup `yolo26_head_kria_top_0/s_axi` dan `M_AXI_HPM0_FPD`):
   - **Master interface:** `/zynq_ultra_ps_e_0/M_AXI_HPM0_FPD`
   - **Clock source for Slave:** `/zynq_ultra_ps_e_0/pl_clk0`
   - **Clock source for Master:** `/zynq_ultra_ps_e_0/pl_clk0`
3. Klik **OK**. Vivado otomatis menambahkan:
   - `ps8_0_axi_periph` (AXI Interconnect / SmartConnect)
   - `rst_ps8_0_100M` (Processor System Reset)
4. Cek secara visual bahwa pin-pin ini terhubung:
   - `zynq_ultra_ps_e_0/pl_clk0` → `maxihpm0_fpd_aclk`, `aclk` (di Interconnect & `yolo26_head_kria_top_0`), `slowest_sync_clk` (di Reset)
   - `rst_ps8_0_100M/peripheral_aresetn` → `yolo26_head_kria_top_0/aresetn`
   - *(Opsional)* Jika tadi mengaktifkan `IRQ0`, tarik kabel dari `yolo26_head_kria_top_0/irq` ke `zynq_ultra_ps_e_0/pl_ps_irq0`.

### 3.5 Cek Peta Alamat di **Address Editor** (Sangat Penting!)
1. Buka tab **Address Editor** (di sebelah tab *Diagram*).
2. Cari baris **`yolo26_head_kria_top_0` / `s_axi` / `reg0`**.
3. Pastikan nilainya cocok dengan driver `kria/kria_host.py`:
   - **Offset Address:** **`0x00A0_00000`** → tulis `0xA000_0000`
   - **Range:** **`16M`** *(atau **`8M`** — karena port `s_axi_awaddr` adalah 24-bit `[23:0]` = 16 MB, Vivado biasanya memberi default `16M`; peta register & RAM memakai `0x000000`–`0x7FFFFF` = 8 MB pertama sehingga `MMIO(0xA0000000, 0x800000)` bekerja persis!)*
   - **High Address:** `0x00A0_FFFF_F` (jika 16M) atau `0x00A0_7FFF_F` (jika 8M).

Peta register internal (relatif terhadap `0xA000_0000`):

| Offset | Nama Window | Ukuran / Fungsi |
| :--- | :--- | :--- |
| `+0x000000` | `CTRL` / `STATUS` / Info | `+0x00 CTRL` (W bit0=`start`), `+0x04 STATUS` (R bit0=`busy`, bit1=`done`), `+0x08 N_ROWS`, `+0x0C CYCLES`, `+0x10 ID` (`0x59323648` = `"Y26H"`), `+0x14 CFG` (`{LANES[15:0], K[15:0]}` = `0x00100064`) |
| `+0x100000` | `PROG` RAM | Program instruksi 24 layer (32-bit) |
| `+0x200000` | `PAR` RAM | Bias + Mult + Shift per channel (64-bit, 2 word 32-bit) |
| `+0x300000` | `WGT` RAM | Bobot INT8 (128-bit = 4 word 32-bit untuk `LANES=16`) |
| `+0x400000` | `LUT` RAM | SiLU LUT 256-entry per layer (32-bit) |
| `+0x500000` | `SIG` RAM | Sigmoid LUT 256-entry (32-bit) |
| `+0x600000` | `ACT` RAM | Input P3/P4/P5 + aktivasi antara (hanya boleh ditulis saat `idle`!) |
| `+0x700000` | `OUT` RAM | Hasil Top-K: 6 word 32-bit per baris `[x1, y1, x2, y2, score, class_id]` |

### 3.6 Validate Design
1. Tekan **`F6`** (atau ikon centang ✓ **Validate Design**).
2. Target: **Validation successful**.
   - **Warning aman yang mungkin muncul:**
     - `s_axi_wstrb` tidak dipakai (normal — driver selalu menulis 32-bit penuh).
     - `irq` unconnected (normal jika mode polling).
   - **Jika muncul error `FREQ_HZ mismatch` pada `s_axi`:** klik kanan pin `aclk` atau pastikan `ps8_0_axi_periph` dan `yolo26_head_kria_top_0` sama-sama disambung ke `pl_clk0`.
   - **Jika muncul Critical Warning `missing AXI_INTERFACE` / `ADDRESS`:** pastikan `Address Editor` sudah *Assigned* (`0xA000_0000`).
3. Tekan **`Ctrl+S`** untuk menyimpan Block Design.

---

## Langkah 4 — Create HDL Wrapper

1. Di panel **Sources**, klik kanan **`yolo26_kria_bd (yolo26_kria_bd.bd)`**.
2. Pilih **Create HDL Wrapper...**
3. Pilih **`Let Vivado manage wrapper and auto-update`** → **OK**.
4. Pastikan **`yolo26_kria_bd_wrapper`** berikon kotak hijau tebal (artinya sudah menjadi **Top Module** untuk Synthesis/Implementation). Jika belum, klik kanan `yolo26_kria_bd_wrapper` → **Set as Top**.

---

## Langkah 5 — Constraints (`.xdc`)

Untuk Block Design `Zynq UltraScale+ MPSoC` yang **tidak** memakai pin eksternal PL (semua komunikasi lewat PS AXI4-Lite):
- **Clock constraint `pl_clk0` otomatis dibuat oleh Vivado** dari konfigurasi IP PS!
- Kamu **tidak perlu** file `.xdc` pin mapping I/O manual!
- **Catatan:** File `create_clock -period 5.000 -name aclk [get_ports aclk]` di `kria/vivado_synth.tcl` hanya untuk mode *out-of-context* (`yolo26_head_kria_top` berdiri sendiri tanpa PS).

---

## Langkah 6 — Run Synthesis

1. Di **Flow Navigator**, klik **SYNTHESIS** → **Run Synthesis** → **OK** (atur jumlah *jobs* sesuai core CPU laptop, mis. 4 atau 8).
2. Tunggu sampai selesai (biasanya beberapa menit).
3. Ketika pop-up muncul, pilih **Open Synthesized Design** → **OK**.
4. **Hal wajib yang harus kamu cek & catat untuk laporan:**
   - **Utilization** (*Report → Report Utilization*): cek **LUT**, **FF**, **DSP48E2**, **BRAM (`RAMB36E2` / `RAMB18E2`)**, dan **URAM (`URAM288`)**.
   - **Pastikan UltraRAM terinferensi!** Cek `ram.rpt` atau Utilization pada `u_act`: harus memakai **`URAM288`**, bukan flip-flop/LUT! *(Jika tidak ingin UltraRAM, lihat catatan `ACT_RAM_STYLE="block"` di `rtl/ram_tdp.v` line 41).*
   - Catat jika ada warning `multi-driven net`, `latch inferred`, atau `RAM not inferred`.

---

## Langkah 7 — Run Implementation

1. Di **Flow Navigator**, klik **IMPLEMENTATION** → **Run Implementation** → **OK**.
2. Tunggu sampai *opt_design → place_design → route_design* selesai.
3. Pilih **Open Implemented Design** → **OK**.
4. **3 Laporan Wajib untuk Laporan & Notebook Benchmark:**
   1. **Timing Summary** (*Report → Timing → Report Timing Summary*):
      - Cek **WNS (Worst Negative Slack)**: **WAJIB `≥ 0.000 ns`**!
      - Cek **TNS (Total Negative Slack)**: **WAJIB `0.000 ns`**.
      - Cek **WHS (Worst Hold Slack)**: **WAJIB `≥ 0.000 ns`**.
      - **Jika WNS < 0:** turunkan `pl_clk0` (mis. dari 200 MHz → 150 MHz → 100 MHz). Kandidat jalur kritis pertama menurut `kria/vivado_synth.tcl`: *UltraRAM read path*, *51-bit requant multiply*, *100-entry sorter compare*.
   2. **Utilization Report** (*Report → Report Utilization* → *Save as file*: `kria/reports/impl_utilization.rpt`):
      - Salin angka **Slice LUTs**, **Slice Registers (FF)**, **DSP48E2**, **Block RAM Tile**, dan **URAM** ke variabel `VIVADO_ACTUAL` di notebook `kria/yolo26_kria_k26c_demo_benchmark.ipynb`!
   3. **Power Report** (*Report → Report Power* → *Save as file*: `kria/reports/impl_power.rpt`):
      - Catat **Total On-Chip Power (W)**, **Dynamic Power (W)**, **Device Static Power (W)**, dan **PL Dynamic Power (W)** untuk dibandingkan dengan pengukuran sensor daya riil di board Kria!

---

## Langkah 8 — Generate Bitstream & Export untuk PYNQ (`.bit` + `.hwh`)

1. Di **Flow Navigator**, klik **PROGRAM AND DEBUG** → **Generate Bitstream** → **OK**.
2. Setelah sukses, cari **DUA file WAJIB untuk PYNQ `Overlay`** di folder project Vivado kamu:
   - **Bitstream (`.bit`):**
     `vivado_proj/yolo26_kria_k26c.runs/impl_1/yolo26_kria_bd_wrapper.bit`
   - **Hardware Handoff (`.hwh`):**
     `vivado_proj/yolo26_kria_k26c.gen/sources_1/bd/yolo26_kria_bd/hw_handoff/yolo26_kria_bd.hwh`
3. Salin keduanya ke folder baru (mis. `kria/bitstream/`) dan **Ubah namanya agar PERSIS SAMA**:
   - `yolo26_kria.bit`
   - `yolo26_kria.hwh`
   *(PYNQ mencari pasangan `.bit` + `.hwh` dengan nama dasar yang identik di direktori yang sama!)*
4. *(Opsional jika memakai Vitis/PetaLinux)*: **File → Export → Export Hardware...** → centang **Include bitstream** → simpan `.xsa`.

---

## Langkah 9 — Upload & Jalankan di Board AMD Kria K26C (JupyterLab / PYNQ)

1. Pastikan board Kria KV260/KR260 sudah menjalankan image **PYNQ-Linux / Kria Ubuntu + PYNQ** (lihat panduan resmi AMD/PYNQ untuk Kria KV260).
2. Upload folder berikut ke board (via `scp` atau drag-and-drop di JupyterLab):
   - `kria/bitstream/yolo26_kria.bit` & `yolo26_kria.hwh`
   - `kria/kria_host.py`
   - `kria/yolo26_kria_k26c_demo_benchmark.ipynb`
   - `assets/gambar_tes.jpeg`
   - `phase_2a/golden/160/` (dan `320/` jika ingin uji resolusi 320×320)
   - `phase_2b/rows.txt` (opsional, untuk verifikasi silang terhadap simulasi RTL Questa)
   - `py/golden.py` (untuk software INT8 timing & bit-exact check)
3. Buka **`kria/yolo26_kria_k26c_demo_benchmark.ipynb`** di JupyterLab → **Run All Cells**!
   - Notebook otomatis mendeteksi apakah `pynq` tersedia.
   - Jika dijalankan **di Kria K26C**, notebook memuat bitstream `yolo26_kria.bit`, mengecek `ID = 0x59323648` dan `CFG = LANES 16, K 100`, menjalankan gambar nyata, mengukur siklus hardware & daya `INA260`, serta membandingkan langsung dengan Software Python & jurnal referensi!
   - Jika dijalankan **di laptop (tanpa `pynq`)**, notebook otomatis masuk **Simulation / Dry-Run Mode** sehingga seluruh visualisasi, benchmark software, analisis lane scaling, area, dan perbandingan jurnal tetap jalan 100%!

---

## Alternatif Cepat (Opsional): Jalankan Otomatis via Tcl

Repositori ini menyediakan **dua** skrip Tcl di folder `kria/`:
1. **`kria/vivado_synth.tcl`** *(bawaan repo, out-of-context synth+place+route 200 MHz tanpa PS)*:
   ```powershell
   cd D:\ITB\Kuliah\Project\computer-vision-amd-kria
   & "D:\Xilinx\2026.1\Vivado\bin\vivado.bat" -mode batch -source kria\vivado_synth.tcl
   ```
2. **`kria/build_kria_bd.tcl`** *(script opsional untuk membangun full project + Block Design `yolo26_kria_bd` + Wrapper secara otomatis)*:
   ```powershell
   cd D:\ITB\Kuliah\Project\computer-vision-amd-kria
   & "D:\Xilinx\2026.1\Vivado\bin\vivado.bat" -mode batch -source kria\build_kria_bd.tcl
   ```
   *(Jalankan versi GUI dulu minimal sekali agar kamu benar-benar paham setiap langkah & konfigurasi!)*

---

## Troubleshooting Cepat

| Gejala / Error | Penyebab | Solusi |
| :--- | :--- | :--- |
| Duplicate module `conv_engine` / `det_post` | File di `v1_reference/rtl/` ikut ditambahkan | Hapus semua file `v1_reference/` dari project Vivado |
| `ID mismatch` saat di PYNQ | Bitstream belum ter-load, salah base address, atau `M_AXI_HPM0_FPD` salah map | Cek `Address Editor` = `0xA000_0000`, cek `yolo26_kria.hwh` bernama sama dengan `.bit` |
| `LANES mismatch` saat di PYNQ | Data `meta.json` dibuat untuk `L=4/8` sedangkan bitstream `L=16` | Pakai `phase_2a/golden/160` atau `320` (keduanya `L=16`) |
| `WNS < 0` di Implementation | Clock `pl_clk0` terlalu tinggi untuk jalur kritis | Turunkan `pl_clk0` di PS (`200 → 150 → 100 MHz`), re-run impl |
| Memory overflow saat pakai `640×640` | `yolo26_head_kria_top.v` saat ini diset `D_ACT=37700` (max `320×320`) | Pakai `160` / `320`, atau regenerate `yolo26_head_kria_top.v` via `py/make_top.py` |
| Timeout di `kria_host.py` saat `run()` | Reset `aresetn` salah polaritas / clock `pl_clk0` mati / belum `load()` | Pastikan `aresetn` terhubung ke `peripheral_aresetn` (active-low) & `load()` dipanggil sebelum `run()` |
