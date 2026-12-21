# Fase 1B — Verifikasi bridge Neck ke Detect Head

21 Desember 2026 · HEAD `c3d7ae8` dengan perubahan lokal · Questa Altera Starter FPGA Edition 2025.2

**FAIL pada kedelapan konfigurasi.** Dengan alamat dasar dan lebar alamat bobot yang sesuai, pengiriman berurutan tetap kehilangan 20 dari 704 word. Head menerima start setelah 684 penulisan. Ketika urutan skala diubah, Head bisa mulai hanya dengan P5 atau tidak mulai sama sekali. RTL produksi belum diubah.

Acuan awal adalah [audit](CODEX_AUDIT.md), [baseline](BASELINE_SIMULATION.md) dan [hasil Neck](PHASE_1A_NECK.md). Temuan di bawah berasal dari [testbench bridge baru](tb/tb_yolo_bridge.sv), pemeriksaan log transaksi dan penelusuran kode. Simulasi penuh YOLO tidak dijalankan.

## 1. Batas dan metode uji

- Instansiasi `rtl/yolo_top.sv` asli, FSM bridge, mux, `yolo26_head_core`, hostmux dan RAM asli. Enam modul upstream diganti selama kompilasi dengan deklarasi port kosong dari header asli. Testbench menggerakkan hanya valid dan data tiga keluaran Neck dengan force. Ready berasal dari DUT. Tidak ada salinan FSM dalam testbench.
- IMG=32, channel 128/128/256, Q8.8, LANES=16, D_ACT=1024, D_WGT=18760. Parameter depth lain mengikuti tb_yolo_top.sv lokal. K tetap default 100. Tidak ada program inferensi yang dimuat. Pemeriksaan berakhir sebelum komputasi Head, setelah mengamati busy selama empat siklus atau batas 820 siklus tanpa start.
- Sumber menahan piksel sampai handshake. Urutan acuan dibentuk saat valid dan ready sama-sama tinggi, dengan indeks terpisah per skala. Tiap word memiliki tag 32 bit unik yang menyandikan alamat acuan. Keempat byte membentuk bagian integer dari empat channel Q8.8 dengan pecahan bervariasi. Pola ini membedakan posisi meski output nyata Neck pada fase 1A jenuh.
- Setiap tepi naik sebelum busy, monitor membaca `u_head_core.u_act.b_we/b_addr/b_din` setelah kedua mux. Mask yang diizinkan 000F, 00F0, 0F00, F000. Alamat host aktual = 4 × alamat RAM + indeks slot. Monitor membandingkan alamat dan payload terhadap antrean, mendeteksi duplikasi serta memeriksa isi akhir `u_act.mem`. Pulsa bridge_we sendiri hanya menyatakan niat tulis.
- Pemeriksaan Python terpisah atas semua baris WRITE mengonfirmasi tag, byte enable, jumlah, dan hasil rekonstruksi memori. Pemeriksaan numerik terhadap bobot pretrained, kalibrasi INT8 dan keluaran deteksi berada di luar fase ini.

## 2. Kontrak alamat

Di `rtl/yolo26_head_axil.v:94,103`, alamat byte AXI direduksi menjadi indeks word host melalui bit [19:2] dalam window. Bridge langsung mengirim indeks word host ke window 5 (ACT). Window 2 untuk bobot. Di `rtl/yolo26_head_core.v:18–23,124–129`, hostmux membagi indeks dengan LANES/4 dan memilih empat byte di dalam baris. Untuk 16 lane, satu baris internal 128 bit berisi empat word host 32 bit.

| Skala | Piksel | Word host/piksel | Rentang host | Rentang internal | Offset byte awal |
|---|---:|---:|---|---|---:|
| P3 | 16 | 32 | 0–511 | 0–127 | 0 |
| P4 | 4 | 32 | 512–639 | 128–159 | 2048 |
| P5 | 1 | 64 | 640–703 | 160–175 | 2560 |

Total 704 word host = 176 baris ACT = 2816 byte. Sesuai dengan n_input_words di [metadata test32](sim/test32/meta.json). Format instruksi di py/golden.py menggunakan header 32 word dan delapan word per layer. Pembacaan prog.hex menunjukkan alamat input internal 0 untuk layer 0/3, 128 untuk 8/11 dan 160 untuk 16/19. Angka ini harus dikalikan empat sebelum diberikan ke parameter base bridge. Kebutuhan total ACT test32 adalah 453 baris termasuk workspace, sehingga D_ACT=1024 cukup.

**Konfigurasi 640 default, hasil hitung statis.** Base 0/204800/256000 benar secara aritmetika untuk channel RTL sekarang. Akhir eksklusif 281600 word melampaui kapasitas HAW=18 (262144 word), AAW=16 (65536 baris) dan D_ACT=37700 (150800 word). P5 melintasi batas HAW. Bahkan hanya untuk masukan diperlukan minimal HAW=19, AAW=17 dan 70400 baris bila semua disimpan sekaligus. AXI window sekarang juga hanya membawa 18 bit indeks. Untuk Zybo, evaluasi tiling dan DDR sebelum memperbesar buffer.

## 3. Matriks hasil

LOCAL_BASE=1 memilih nilai lokal 0/128/160. LOCAL_BASE=0 menguji 0/512/640 melalui override di testbench khusus. Tidak ada parameter proyek yang diubah. Angka sesudah tanda garis miring pada kolom RAM menunjukkan alamat yang belum pernah ditulis dan alamat yang sudah ditulis tetapi berisi nilai salah. Ketiganya berjumlah 704. Kolom luar menghitung transaksi di luar rentang masukan 0–703, masih di dalam kedalaman RAM fisik simulasi.

| Mode dan kondisi | LOCAL_BASE | WAW | Tulis aktual | Alamat salah | Tulis ulang | Luar | RAM benar / kosong / salah | Siklus start |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| 0 berurutan, konfigurasi lokal | 1 | 14 | 684 | 188 | 186 | 0 | 372 / 206 / 126 | 727 |
| 0 berurutan, base sesuai | 0 | 14 | 684 | 0 | 0 | 0 | 684 / 20 / 0 | 727 |
| 0 berurutan, base dan WAW sesuai | 0 | 15 | 684 | 0 | 0 | 0 | 684 / 20 / 0 | 727 |
| 1 tiga sumber bersamaan | 0 | 15 | 684 | 0 | 0 | 0 | 684 / 20 / 0 | 727 |
| 2 empat P3 lalu satu P4, empat putaran, lalu P5 | 0 | 15 | 684 | 465 | 124 | 62 | 126 / 206 / 372 | 727 |
| 3 P5 lebih dahulu | 0 | 15 | 64 | 0 | 0 | 0 | 64 / 640 / 0 | 67 |
| 4 frame berikutnya menunggu | 0 | 15 | 684 | 0 | 0 | 0 | 684 / 20 / 0 | 727 |
| 5 delapan P3, empat P4, delapan P3, lalu P5 | 0 | 15 | 683 | 435 | 124 | 187 | 124 / 332 / 248 | Tidak ada |

Semua payload yang mencapai port cocok dengan tag sumber menurut urutan penerimaan, termasuk saat alamat tujuannya salah. Tidak ditemukan mask ilegal. Setiap simulasi berakhir dengan satu $fatal dari pemeriksa kontrak dan nol warning. Kompilasi lulus tanpa error atau warning. FAIL merupakan reproduksi cacat, bukan kegagalan tool.

## 4. Cacat terkonfirmasi

### 4.1 Base testbench lokal salah satuan

Pada tb/tb_yolo_top.sv lokal, transfer P4 pertama menulis alamat 128 saat acuan 512. Word terakhir P5 menuju 223 alih-alih 703. P4 dan P5 menimpa P3 dan saling tumpang tindih. Hasil akhir hanya 372 lokasi benar. Ini kesalahan konfigurasi testbench integrasi yang sudah ada. File tersebut tetap utuh.

### 4.2 Alamat bobot test32 terpotong

wgt.hex memiliki 18760 baris, sesuai metadata. D_WGT=18760 cukup, tetapi WAW=14 hanya mengalamati 16384 baris. Probe host menulis slot pertama pada empat baris melalui alamat host 4 × indeks baris.

| Baris diminta | WAW=14 aktual | WAW=15 aktual |
|---:|---:|---:|
| 0 | 0 | 0 |
| 16383 | 16383 | 16383 |
| 16384 | 0 | 16384 |
| 18759 | 2375 | 18759 |

Baris 0 berubah dari 11223344 menjadi 99AABBCC pada WAW=14 dan tetap 11223344 pada WAW=15. Pembacaan deskriptor prog.hex menunjukkan layer 20 memakai baris 15576–17623 dan layer 23 mencapai 18759. Di conv_engine.v:89–90, jalur baca juga memotong w_adr ke WAW bit. Alias tulis diukur langsung, dampak baca diturunkan dari kode. Pemuatan hierarkis dengan readmemh dapat melewati pemotongan sisi host. Default Kria D_WGT=9503 muat dalam 14 bit namun tidak cukup untuk test32.

### 4.3 Hilangnya word terakhir saat kembali ke IDLE

Pada yolo_top.sv:374,415–470,485–489, data, alamat dan bridge_we diregister. Saat state sudah IDLE, bridge_active rendah sehingga mux memilih host tepat ketika word terakhir seharusnya masuk RAM. Dalam aliran berurutan, alamat hilang persis 32k−1 untuk k=1…20. P3 menerima 496/512, P4 124/128 dan P5 64/64. Word 703 selamat karena state berikutnya B_TRIGGER masih mempertahankan jalur bridge. Pada mode 5, P5 juga kembali ke IDLE dan kehilangan word terakhir.

~~~text
# LOST expected=31 generated=31 active=0
# LOST expected=63 generated=63 active=0
# WRITE 726 703 703 3e1932bf f000
# START cycle=727 last_write=726 writes=684 input=16/4/1 fire=000
~~~

### 4.4 Counter piksel dipakai bersama

FSM hanya memiliki satu pix_cnt. Setelah empat P3 pada mode 2, P4 pertama memakai indeks 4 sehingga alamat aktual 640, seharusnya 512. Mode 5 menghasilkan alamat 768 untuk P4 pertama. Alamat aktual tertinggi berturut-turut 990 dan 958. Mode 5 menghasilkan niat tulis P5 terakhir di 959 dan tidak memasuki B_TRIGGER. Seluruh 21 piksel sudah diterima, tetapi tidak ada start hingga batas 820 siklus. Setelah itu FSM berada di IDLE tanpa stimulus baru.

### 4.5 Start tidak menunggu frame lengkap dan ada celah penerimaan

FSM memicu Head hanya berdasarkan piksel terakhir P5. Dalam aliran normal start terjadi satu siklus setelah penulisan terakhir yang benar-benar sampai, tetapi 20 word masih hilang. Pada mode 3, start terjadi setelah P5 saja, tanpa P3 atau P4. Mode 4 menyajikan piksel P3 frame berikutnya saat P5 sedang diserialisasi. Pada tepi start, state sudah IDLE dan busy belum naik sehingga P3 tambahan diterima. Mode 3 dan 4 masing-masing mencatat tiga pulsa bridge_we selama empat siklus pengamatan busy. Port ACT saat itu milik Head. Pulsa ini tidak dihitung sebagai write frame pertama.

~~~text
# START cycle=67 last_write=66 writes=64 input=0/0/1 fire=001
# START cycle=727 last_write=726 writes=684 input=16/4/1 fire=001
~~~

## 5. Backpressure dan batas kesimpulan

Mode 1 menahan tiga sumber secara bersamaan. Tercatat 660 siklus dengan sedikitnya satu sumber valid tertahan dibanding 640 pada mode 0. Prioritas Small lalu Medium lalu Large membuat aliran bersamaan terserialisasi. Tidak ada grant ganda atau ready tinggi selama busy yang diamati. Mode 2 dan 5 sengaja menyisipkan jeda pada Small agar Medium bisa diterima lebih awal. Bridge tidak menyediakan ready dari RAM untuk menunda write individual. Uji tidak mengarang sinyal tersebut.

**Belum dikonfirmasi pada pipeline penuh.** Sumber uji mematuhi valid/ready biasa. Fase 1A menemukan valid Small dan Medium Neck bergantung pada ready. Keterjangkauan jadwal ekstrem seperti P5 pertama, starvation pada aliran kontinu, konflik host bersamaan dan dampak pada deteksi nyata belum diuji. Tidak ada kesimpulan deadlock penuh. Pergeseran Q8.8 ke INT8 sesuai tag uji, tetapi skala pretrained belum divalidasi.

## 6. Usulan perbaikan minimum, menunggu persetujuan

1. Perbaiki konfigurasi test32 menjadi base host 0/512/640 dan WAW=15. Turunkan base dari ukuran tensor dan tambahkan pemeriksaan kapasitas, overlap dan lebar alamat saat elaborasi. Periksa K=100 terhadap maxdet=16 secara terpisah.
2. Pertahankan kepemilikan mux selama write terdaftar, termasuk siklus drain terakhir. Contoh kondisi kepemilikan adalah bridge_active atau bridge_we. Pastikan host tidak dianggap menerima transaksi selama port masih dipakai.
3. Gunakan penghitung independen per skala. Simpan status selesai sampai frame berakhir dan hentikan ready untuk skala yang kuotanya penuh. Jangan reset penghitung hanya karena skala lain berganti.
4. Picu start satu kali sesudah semua write tiap skala diterima port RAM. Tahan ready rendah pada drain, start tertunda, tepi penerimaan start dan selama busy. Buka kembali untuk frame baru setelah selesai.
5. Ulangi regresi. Target tiap frame adalah 704 alamat unik benar, tanpa write hilang, duplikat, alamat di luar rentang atau grant tambahan. Mode 3 harus melanjutkan P3/P4 sebelum start. Mode lokal sengaja menjadi kontrol negatif sampai konfigurasinya diselaraskan.

## 7. Reproduksi terisolasi

Jalankan dari root proyek pada Bash dengan Questa dan lisensi sesi aktif. Header sementara hanya berisi deklarasi modul upstream. Jangan kompilasi implementasi upstream bersama shell tersebut. Setiap kasus berjalan dalam proses baru. Log disimpan di direktori sementara. Gunakan hasil pemeriksa di log karena kode keluar simulator saja tidak menjamin PASS.

~~~bash
R=$PWD
D=$(mktemp -d) || exit 1
for f in rtl/{backbone_l0_l5,c3k2,conv_kxk}.sv rtl/{yolo_sppf,yolo_c2psa,yolo_neck_fusion}.v; do
    sed -n '/^module /,/^);/p' "$f"
    echo endmodule
done > "$D/shells.sv"
cd "$D" || exit 1
vlib work
vlog -sv shells.sv "$R"/rtl/{stream_fifo.sv,ram_tdp.v,topk_sorter.v,conv_engine.v,det_post.v,yolo26_head_core.v,yolo_top.sv} "$R"/tb/tb_yolo_bridge.sv || exit 1
for spec in 0:1:14 0:0:14 0:0:15 1:0:15 2:0:15 3:0:15 4:0:15 5:0:15; do
    IFS=: read -r mode local_base waw <<< "$spec"
    timeout -k 3 30 vsim -c tb_yolo_bridge -gLOCAL_BASE=$local_base -gWAW=$waw +mode=$mode +trace -onfinish exit -do 'run -all; quit -f' > "$spec.log" 2>&1
    grep -E 'WGT requested|alias=|FIRST_ADDR|LOST|START cycle|mode=|addr_err|busy_attempts|Fatal|PASS' "$spec.log"
done
~~~

Fase 1B berhenti pada verifikasi. Tidak ada perbaikan produksi, perubahan testbench lama, commit atau push.
