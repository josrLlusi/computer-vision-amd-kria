# Fase 1C — Perbaikan bridge Neck ke Detect Head

21 Desember 2026 · HEAD c3d7ae8 beserta perubahan lokal · Simulasi fungsional

**Lulus 8/8 skenario positif, 2/2 kontrol negatif gagal sesuai tujuan, dan 8/8 regresi terkait lulus.** Pada sembilan frame lengkap dari delapan skenario positif terakhir, setiap frame menghasilkan 704 alamat unik dengan 704 word benar. Tidak ada word hilang, tertimpa, di luar rentang, atau salah isi. Tepat satu start diterima per frame setelah penulisan terakhir. Ini menutup temuan bridge [Fase 1B](PHASE_1B_BRIDGE.md) pada konfigurasi test32 yang diuji.

## Perubahan

| File | Perubahan relatif terhadap awal fase |
|---|---|
| [rtl/yolo_top.sv](rtl/yolo_top.sv#L350) | Satu-satunya RTL produksi yang berubah. Diff 46 baris ditambahkan dan 50 dihapus. Mengganti pix_cnt dan B_TRIGGER, memperbaiki pemilihan mux, handshake dan start. |
| [tb/tb_yolo_top.sv](tb/tb_yolo_top.sv#L35) | P3 tetap 0. Base P4 = P3_EXP × 32 = 512 dan P5 = (P3_EXP + P4_EXP) × 32 = 640. WAW = $clog2(18760) = 15. Perubahan lokal pengguna untuk pemuatan, depth dan monitor dipertahankan. |
| [tb/tb_yolo_bridge.sv](tb/tb_yolo_bridge.sv) | Default WAW 15, tambahan mode 6–7, uji reset di tengah write, dua frame berbeda, pemantauan seluruh interval busy sampai done, pemeriksaan start dan kesiapan kembali. Konfigurasi lama masih dapat dipilih sebagai kontrol negatif. |

Host memilih word 32 bit. Pada 16 lane satu baris RAM 128 bit berisi empat word host. Rentang P3/P4/P5 adalah 0–511, 512–639 dan 640–703, sesuai base internal 0/128/160. D_ACT=1024 cukup untuk kebutuhan test32 sebanyak 453 baris termasuk workspace. D_WGT=18760 memerlukan 15 bit alamat. Override WAW berlaku pada konfigurasi uji tanpa mengubah default target lain.

### Urutan kerja bridge

1. Setiap skala punya counter selebar $clog2(PIXELS+1). Counter bertambah ketika word terakhir piksel masuk register keluaran. Nilai terminal menutup ready skala itu. Arbitrase hanya mempertimbangkan skala yang masih dapat diterima, dengan prioritas Small, Medium, Large.
2. Mux tetap milik bridge selama FSM aktif atau bridge_we terdaftar masih tinggi. Karena RAM tidak menyediakan ready terpisah, port menerima write saat tepi naik dengan byte enable aktif dan Head belum busy. Pada tepi ini FSM boleh menerima piksel berikutnya dari skala yang belum penuh.
3. Ketika ketiga counter penuh dan bridge_we aktif di IDLE, tepi yang menyelesaikan write terakhir juga meregister pulsa start. Head baru membaca pulsa pada tepi berikutnya. Tidak ada grant selama reset, pulsa start atau busy. Ketiga counter tetap penuh sampai head_done, lalu dibersihkan bersama. Reset menghapus transaksi tertunda dan counter.
4. Rumus ukuran memakai parameter dimensi dan channel produksi. Presisi Q8.8 ke INT8, susunan byte, arsitektur YOLO dan conv_engine tetap sama. Pemeriksaan SHA-256 untuk sumber lain dan testbench lama yang tidak menjadi sasaran perubahan lulus, termasuk Neck Fase 1A. Pemeriksaan git diff --check bersih.

## Hasil bertahap dan status proses

Questa Altera Starter 2025.2 menjalankan skrip reg yang ditinjau di direktori sementara. Satu proses terpisah per kasus, timeout 45 detik. Setiap tahap mencakup delapan positif dan dua kontrol. Empat kompilasi berhasil tanpa error atau warning. Semua 40 status proses dan log diperiksa satu per satu.

| Tahap | Perubahan yang diuji | Mode positif PASS | FAIL positif | Kontrol negatif |
|---|---|---|---|---|
| config | Konfigurasi test32 dan penambahan dua urutan input | 0/8 | Semua, termasuk 684/704 pada mode 0 | 2 FAIL |
| mux | Pertahankan mux sampai word terakhir | 3/8, mode 0, 1, 6 | 2, 3, 4, 5, 7 | 2 FAIL |
| counter | Counter, penutupan skala, start setelah write, penguncian sampai done | 8/8 | Tidak ada | 2 FAIL |
| frames | Pengujian diperkuat untuk reset, dua frame dan siklus Head lengkap | 8/8 | Tidak ada | 2 FAIL |

**Status keluar dan hasil fungsional dinilai terpisah.** Fungsi pembungkus timeout di luar skrip merekam status sebelum operasi `|| true`. Semua proses Questa mengembalikan 0, termasuk saat $fatal dengan -onfinish exit. Urutan empat angka di bawah adalah config / mux / counter / frames. Semua log berakhir normal tanpa timeout. Setiap PASS memiliki marker PASS dan 0 error, 0 warning. Setiap FAIL memiliki marker Fatal: FAIL bridge contract dan 1 error, 0 warning. Pemeriksa terpisah merekonstruksi RAM dari baris WRITE, memeriksa tag dan byte enable serta membandingkan hasilnya dengan laporan testbench.

| Mode:LOCAL_BASE:WAW | Stimulus | Status proses per tahap | Hasil terakhir | Word benar |
|---|---|---|---|---:|
| 0:0:15 | P3, P4, P5 berurutan | 0/0/0/0 | PASS | 704 |
| 1:0:15 | Tiga sumber bersamaan | 0/0/0/0 | PASS | 704 |
| 2:0:15 | Empat P3 lalu satu P4, empat putaran, lalu P5 | 0/0/0/0 | PASS | 704 |
| 3:0:15 | P5 pertama | 0/0/0/0 | PASS | 704 |
| 4:0:15 | Piksel frame berikutnya sudah menunggu | 0/0/0/0 | PASS | 704 + 704 |
| 5:0:15 | Delapan P3, semua P4, sisa P3, P5 | 0/0/0/0 | PASS | 704 |
| 6:0:15 | P4 pertama | 0/0/0/0 | PASS | 704 |
| 7:0:15 | Reset saat transfer, lalu P3, P5, P4 | 0/0/0/0 | PASS | 704 |
| 0:1:14 | Base lama dan WAW sempit | 0/0/0/0 | FAIL yang diharapkan | 384 |
| 0:0:14 | Base sesuai, WAW sempit | 0/0/0/0 | FAIL yang diharapkan | 704 |

Enam urutan positif Fase 1B dipertahankan. Dua konfigurasi lama yang sengaja salah tetap menjadi kontrol di luar delapan positif. Mode 6 dan 7 menambah cakupan urutan skala.

### Bukti waktu, data dan kontrol

- Siklus relatif setiap frame positif terakhir sama. Write terakhir diterima pada 726, Head menerima start pada 727 dengan input 16/4/1 dan fire=000, lalu done teramati pada 867. Tidak muncul grant atau upaya write bridge selama busy. Tidak ada start ganda, dini, atau hilang.
- Mode 4 menawarkan piksel pertama frame kedua sejak P5 masih diserialisasi. Data tetap ditahan melewati start dan busy. Tanpa reset, frame kedua memakai komplemen bit seluruh tag frame pertama agar isi lama tidak dapat menghasilkan kelulusan palsu. Kedua frame melewati pemeriksaan RAM secara terpisah.
- Mode 7 menyelesaikan P5 lalu menginterupsi serialisasi P3 saat bridge_we tinggi. Reset ditahan dua siklus. Ready, busy, start dan byte enable nol saat diperiksa. Selanjutnya semua 704 word ditulis ulang dan diverifikasi. Reset tidak perlu menghapus seluruh array RAM.
- Kontrol 0:1:14 menghasilkan alamat pertama yang salah 128 alih-alih 512, 192 alamat salah, 192 penulisan ulang, 192 alamat kosong dan 128 berisi nilai salah. Flag early juga menandai alamat salah dalam pemeriksa lama. Pulsa fisik tetap pada siklus 727.
- Kedua kontrol WAW=14 memetakan baris 16384 ke 0 dan 18759 ke 2375. Nilai baris 0 berubah dari 11223344 menjadi 99AABBCC. Pada 0:0:14 seluruh ACT benar dan hanya pemeriksaan bobot gagal. Dengan WAW=15 keempat probe 0, 16383, 16384 dan 18759 sesuai dan baris 0 tetap utuh.

## Regresi yang sebelumnya lulus

ModelSim Intel FPGA Starter 2020.1 menjalankan salinan terisolasi sumber saat ini. Adapter sementara yang ditinjau menerjemahkan parameter Icarus ke ModelSim untuk run_tests.sh LANES=16 dan merekam PIPESTATUS[0] sebelum hasil tee dapat menutupi kegagalan simulator. Status Neck dicatat melalui wait. Timeout 120 detik per Head/AXI dan 150 detik untuk Neck. Semua log mencatat $finish, 0 error dan 0 warning. run_tests.sh keluar 0 dengan tujuh PASS dari pemeriksa Python. Kompilasi sumber lengkap termasuk tb_yolo_top.sv berhasil tanpa warning.

| Uji | Status proses | Hasil | Siklus Head | ACT cocok | Box cocok | Baris cocok |
|---|---:|---|---:|---:|---:|---:|
| Neck | 0 | PASS, 64/16/4 normal dan dengan jeda | — | — | — | — |
| Head A | 0 | PASS | 33045 | 296/296 | 336/336 | 16/16 |
| Head B | 0 | PASS | 34517 | 296/296 | 336/336 | 84/84 |
| Head C | 0 | PASS | 136909 | 1200/1200 | 1344/1344 | 40/40 |
| Head D | 0 | PASS | 136909 | 1200/1200 | 1344/1344 | 40/40 |
| Head E | 0 | PASS | 103249 | 900/900 | 1008/1008 | 40/40 |
| AXI A | 0 | PASS, IRQ=1 | 33045 | 296/296 | Tidak diuji | 16/16 |
| AXI C | 0 | PASS, IRQ=1 | 136909 | 1200/1200 | Tidak diuji | 40/40 |

## Reproduksi dan batas verifikasi

Gunakan resep kompilasi terisolasi di [PHASE_1B_BRIDGE.md](PHASE_1B_BRIDGE.md#7-reproduksi-terisolasi) dengan sumber saat ini. Tambahkan tb/tb_yolo_top.sv pada daftar kompilasi dan pakai sepuluh kombinasi pada tabel Fase 1C. Contoh loop setelah kompilasi dalam direktori kerja simulator:

~~~bash
for spec in 0:0:15 1:0:15 2:0:15 3:0:15 4:0:15 5:0:15 6:0:15 7:0:15 0:1:14 0:0:14; do
    IFS=: read -r mode base waw <<< "$spec"
    rc=0
    timeout -k 3 45 vsim -c tb_yolo_bridge -gLOCAL_BASE=$base -gWAW=$waw +mode=$mode +trace -onfinish exit -do 'run -all; quit -f' > "$spec.log" 2>&1 || rc=$?
    printf '%s %s\n' "$spec" "$rc"
    grep -E 'WGT requested|alias=|FIRST_ADDR|START cycle|DONE frame|RESET mid|addr_err|busy_attempts|Fatal|PASS|Errors:' "$spec.log"
done
~~~

- Bridge, mux, RAM dan kontrol Head asli digunakan. Enam modul upstream memakai deklarasi port kosong. Testbench memaksa data/valid di batas Neck dan mengambil ready dari DUT. Program sintetis nol layer konvolusi dan tiga grid 1×1 menggerakkan FSM Head sampai done. Tidak ada force pada busy atau done.
- Skenario positif memakai konfigurasi test32 pada instans bridge terisolasi. Testbench top lengkap hanya dikompilasi. Tidak dilakukan simulasi YOLO penuh, pengukuran akurasi pretrained, pengujian ulang Head 160×160, sintesis, atau uji perangkat fisik.
- Konfigurasi 640, kapasitas memori Zybo, kalibrasi INT8, saturasi dan ketergantungan valid pada ready di Neck masih mengikuti batas fase sebelumnya. Protokol host bersamaan dan RAM dengan latensi atau backpressure tambahan tidak diuji. K tetap 100 pada top, sedangkan metadata sintetis test32 memakai maxdet=16.
- Skrip reg, adapter, log dan pemeriksa tambahan bersifat sementara. Tidak ada instalasi Vivado, commit atau push. Fase 1C berhenti setelah verifikasi ini.
