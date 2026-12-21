# Fase 1A — Perbaikan testbench Neck Fusion

21 Desember 2026 · HEAD c3d7ae8 dengan perubahan lokal · ModelSim Intel FPGA Starter Edition 2020.1

**PASS untuk aliran data pada dua frame uji.** Small, Medium dan Large masing-masing menerima 64, 16 dan 4 transfer per frame. Urutan baca FIFO sesuai urutan tulis. Ada risiko protokol pada Small dan Medium. Kebenaran numerik YOLO26n belum terbukti karena semua channel keluaran jenuh pada 0x7FFF.

## Ruang lingkup dan diagnosis awal

Acuan [audit](CODEX_AUDIT.md) dan [baseline](BASELINE_SIMULATION.md). Satu-satunya sumber proyek yang diubah pada fase ini adalah [tb/tb_yolo_neck_fusion.v](tb/tb_yolo_neck_fusion.v). RTL produksi, arsitektur, tb_yolo_top.sv dan uji lain tetap utuh.

Baris asli 113 dan 145 berisi assignment p5_valid_in dan p3_valid_in dengan ekspresi ilegal `1 me` (vlog-13069). Baris berikutnya sudah mengaktifkan P5 untuk pengiriman normal dan menonaktifkan P3 setelah jeda. Kedua baris rusak dihapus.

Pengulangan pertama dengan skrip build yang ditinjau berhasil dikompilasi. Simulasi memberi enam peringatan vsim-3015. Bus P3/P4/P5 pada testbench dan keluaran pasangannya selebar 2048/4096/8192 bit, sementara DUT yang diberi DATA_WIDTH=8 mengharapkan 1024/1024/2048 bit. Pada 45 ns hanya P5 diterima. Selama pulsa kedua pada 155–185 ns, P4 diterima empat kali dan P5 dua kali. Total masukan 0/4/3 dan keluaran 0/0/0. Pesan selesai semula tidak menyatakan keberhasilan uji.

Sumber lama mematikan valid setelah waktu tetap tanpa menunggu ready tiap masukan. Beat bisa hilang saat ready rendah atau diterima berulang saat ready tinggi. Jeda Head juga berakhir sebelum keluaran tersedia. Karena itu perbaikan sintaks saja tidak cukup untuk menguji Neck.

## Perubahan testbench dan cara mengulang

- Lebar data 16 bit Q8.8, channel 128/128/256 sesuai default DUT. Grid uji P3 8×8, P4 4×4 dan P5 2×2 memberi beberapa posisi pada setiap skala. Ukuran ini hanya parameter instans simulasi.
- Sumber menyiapkan data pada tepi turun, menahan indeks sampai valid dan ready sama-sama tinggi pada tepi naik. Setiap channel menerima pola dasar 0x00A5, 0x005A atau 0x00FF ditambah indeks piksel per skala.
- Dua kasus dipisahkan reset tiga siklus. Kasus normal selalu siap. Kasus kedua mengulang frame yang sama agar bisa dibandingkan. Small, Medium dan Large menahan ready rendah pada 2 dari 5, 3 dari 7 dan 4 dari 9 siklus. Clock 100 MHz. Jendela pengamatan 400 siklus per kasus, termasuk waktu untuk mendeteksi keluaran ekstra.
- Testbench menghitung transfer, menolak X/Z pada payload yang diterima, mendeteksi jumlah kurang atau berlebih dan membandingkan setiap vektor dengan indeks yang sama dari kasus pertama. Kegagalan memanggil $fatal.

Untuk mengulang uji mandiri dari root proyek dengan ModelSim di PATH, gunakan direktori kerja baru. Periksa pesan PASS dan kesalahan simulator.

~~~bash
R="$PWD"
d=$(mktemp -d) || exit 1
cd "$d" || exit 1
vlib work
vlog -sv "$R"/rtl/stream_fifo.sv "$R"/rtl/yolo_*.v "$R"/tb/tb_yolo_neck_fusion.v || exit 1
timeout -k 4 150 vsim -c tb_yolo_neck_fusion -onfinish exit -do 'run -all; quit -f'
~~~

Pengujian aktual memakai skrip diag yang ditinjau dengan library RTL hasil build, timeout 150 detik dan pemantau pasif probe.sv sebagai top tambahan. Eksekusi diulang dengan pencatatan pointer FIFO. Kedua eksekusi lulus. Pemantau dan pemeriksa log Python hanya ada di direktori sementara. Perintah mandiri di atas menjalankan pemeriksaan bawaan testbench tanpa pengukuran internal tambahan.

## Hasil simulasi

~~~text
# stall=0 input=64/16/4 output=64/16/4
# stall=1 input=64/16/4 output=64/16/4
# PASS aliran data Neck
# Errors: 0, Warnings: 0
~~~

Simulasi berakhir pada 8060 ns. Siklus dihitung dari nol setelah reset setiap kasus. Kolom tertahan menghitung siklus FIFO berisi data dan ready Head rendah.

| Skala | Transfer normal | Transfer dengan jeda | Siklus pertama–terakhir normal | Dengan jeda | Tertahan | Alamat FIFO |
|---|---:|---:|---:|---:|---:|---|
| Small | 64 | 64 | 62–125 | 62–167 | 42 | 0–63 |
| Medium | 16 | 16 | 102–156 | 108–199 | 12 | 0–15 |
| Large | 4 | 4 | 183–219 | 202–265 | 9 | 0–3 |

### Pemeriksaan tambahan dari log

- Selama 800 siklus aktif, sinyal kontrol yang dipantau bernilai 0 atau 1. Data terdepan stabil selama tertahan hingga transfer. Tidak ada kehilangan atau duplikasi alamat FIFO keluaran. Pointer tulis dan baca cocok dengan jumlah beat diproduksi dan diterima pada setiap siklus.
- Setiap beat yang diterima cocok dengan vektor sebelum FIFO pada indeks yang sama. Ketiga skala mulai berurutan Small, Medium, Large. Small dan Medium tumpang tindih dalam waktu. Urutan diperiksa per skala.
- Keempat concat cocok dengan susunan dan indeks pembanding dalam kedua kasus. P5 diperbesar 2× lalu digabung P4 (16 beat), TD1 diperbesar 2× lalu digabung P3 (64), Small diambil pada koordinat ganjil lalu digabung skip TD1 (16), Medium diambil pada koordinat ganjil lalu digabung skip P5 (4). Pembanding memakai data masukan dan hasil antara DUT, mengikuti operasi sampling RTL saat ini.
- Semua 11.264 nilai channel per frame bernilai 0x7FFF (maksimum positif Q8.8). Data yang identik membuat pertukaran piksel di dalam komputasi tidak terdeteksi lewat pembandingan payload saja. Pointer menunjukkan urutan transport FIFO. Tidak ada referensi independen untuk membuktikan urutan spasial hasil konvolusi atau akurasi numerik. Pola masukan positif dan bobot sintetis positif di rtl/yolo_conv.v dapat memicu saturasi.

## Temuan RTL terpisah — belum diperbaiki

1. **Ketergantungan valid pada ready.** Di rtl/yolo_neck_fusion.v baris 222–225 dan 300–303, head_small_valid dan head_medium_valid berasal dari top_fire dan mid_fire yang menyertakan ready konsumen. Pada seluruh 42 dan 12 siklus tertahan, valid eksternal rendah meskipun FIFO berisi data. Large tetap valid pada seluruh 9 siklus tertahan. Jika kontrak antarmuka adalah ready/valid standar, sumber Small dan Medium tidak menawarkan data secara independen. Konsumen yang menunggu valid sebelum memberi ready berisiko saling menunggu. Pola periodik di sini memulihkan ready secara mandiri sehingga tidak terjadi deadlock. Evaluasi pemisahan valid dari fire sambil menjaga fork ke downsample tetap atomik.
2. **Risiko overflow lintas frame.** Keluaran C3k2 menuju FIFO tanpa jalur penghentian saat FIFO penuh. Puncak okupansi keluaran 25/72, 2/24 dan 1/12. Tidak ada overflow pada pengujian ini. Reset di antara frame membatasi bukti untuk operasi kontinu.
3. **Batas kesetaraan model.** Downsample memilih piksel ganjil, sementara model pretrained memerlukan konvolusi stride 2 berbobot. Kecocokan concat di atas hanya memeriksa perilaku RTL yang tersedia. Penilaian numerik memerlukan stimulus tidak jenuh dan golden model independen.

Fase dihentikan setelah verifikasi Neck. Tidak dilakukan perubahan RTL, pengujian ulang top, sintesis, commit atau push.
