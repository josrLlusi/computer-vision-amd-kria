"""
buat_laporan_tahap2.py - Membuat PDF laporan progress tahap 2 (layer 6-22 YOLO26n di PL, uji murni FPGA).

Semua kotak bukti dibaca langsung dari file di catatan/bukti/ (log ModelSim, laporan Vivado, keluaran
notebook board), jadi isi kotak bukti = isi file asli.

Jalankan dari root repo:
  python catatan/laporan/buat_laporan_tahap2.py
Keluaran: catatan/laporan/laporan_progress_tahap2_2026-12-23.pdf
"""
import os
import re

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BUKTI = os.path.join(ROOT, "catatan", "bukti")
OUT = os.path.join(HERE, "laporan_progress_tahap2_2026-12-23.pdf")

# ---------------------------------------------------------------------------
# Gaya
# ---------------------------------------------------------------------------
ss = getSampleStyleSheet()
BIRU = colors.HexColor("#1F3B5C")
ABU = colors.HexColor("#F2F4F7")
GARIS = colors.HexColor("#B8C2CC")
HIJAU = colors.HexColor("#E3F1E5")

st = {
    "judul": ParagraphStyle("judul", parent=ss["Title"], fontSize=20, leading=25, textColor=BIRU),
    "sub": ParagraphStyle("sub", parent=ss["Normal"], fontSize=12, leading=16, alignment=TA_CENTER),
    "h1": ParagraphStyle("h1", parent=ss["Heading1"], fontSize=15, leading=19, textColor=BIRU,
                         spaceBefore=10, spaceAfter=6),
    "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12, leading=15, textColor=BIRU,
                         spaceBefore=8, spaceAfter=4),
    "p": ParagraphStyle("p", parent=ss["Normal"], fontSize=10, leading=14, spaceAfter=5),
    "li": ParagraphStyle("li", parent=ss["Normal"], fontSize=10, leading=14, leftIndent=14,
                         bulletIndent=4, spaceAfter=2),
    "sel": ParagraphStyle("sel", parent=ss["Normal"], fontSize=8.5, leading=11),
    "selb": ParagraphStyle("selb", parent=ss["Normal"], fontSize=8.5, leading=11,
                           fontName="Helvetica-Bold", textColor=colors.white),
    "cap": ParagraphStyle("cap", parent=ss["Normal"], fontSize=8, leading=10,
                          textColor=colors.HexColor("#555555"), spaceBefore=2),
    "kode": ParagraphStyle("kode", fontName="Courier", fontSize=6.8, leading=8.4),
}


def P(t, s="p"):
    return Paragraph(t, st[s])


def L(items):
    return [Paragraph(t, st["li"], bulletText="-") for t in items]


def tabel(rows, widths, sorot=None):
    """rows[0] = kepala. sorot = indeks baris yang diberi latar hijau (pilihan yang dipakai)."""
    data = [[Paragraph(str(c), st["selb"]) for c in rows[0]]]
    data += [[Paragraph(str(c), st["sel"]) for c in r] for r in rows[1:]]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    gaya = [("BACKGROUND", (0, 0), (-1, 0), BIRU),
            ("GRID", (0, 0), (-1, -1), 0.4, GARIS),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    for i in range(1, len(data)):
        if sorot and i in sorot:
            gaya.append(("BACKGROUND", (0, i), (-1, i), HIJAU))
        elif i % 2 == 0:
            gaya.append(("BACKGROUND", (0, i), (-1, i), ABU))
    t.setStyle(TableStyle(gaya))
    return t


# ---------------------------------------------------------------------------
# Bukti: kutipan langsung dari file
# ---------------------------------------------------------------------------
def baca(rel):
    with open(os.path.join(BUKTI, rel), encoding="utf-8", errors="replace") as f:
        return f.read().splitlines()


def kutip(rel, pola, maks=40, konteks_wns=False):
    """Baris yang cocok dengan salah satu regex di `pola`, urut seperti di file."""
    lines = baca(rel)
    rx = [re.compile(p) for p in pola]
    out = []
    for i, ln in enumerate(lines):
        if any(r.search(ln) for r in rx):
            out.append(ln.rstrip())
            if konteks_wns and "WNS(ns)" in ln:
                out += [lines[i + 1].rstrip(), lines[i + 2].rstrip()]
    return out[:maks]


def potong(ln, n=118):
    return ln if len(ln) <= n else ln[:n - 3] + "..."


def kotak(rel, baris, judul=None):
    teks = "\n".join(potong(b) for b in baris) or "(tidak ada baris yang cocok)"
    pre = Preformatted(teks, st["kode"])
    t = Table([[pre]], colWidths=[17 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FAFAF7")),
                           ("BOX", (0, 0), (-1, -1), 0.5, GARIS),
                           ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5)]))
    cap = P(f"Bukti{': ' + judul if judul else ''} - kutipan file <font face='Courier'>catatan/bukti/{rel}</font>",
            "cap")
    return KeepTogether([t, cap, Spacer(1, 6)])


UTIL = [r"^\| (CLB LUTs\*?|CLB Registers|Block RAM Tile|DSPs) +\|", r"Design State", r"Device  +:"]
TIM = [r"WNS\(ns\)", r"Timing constraints are not met|All user specified timing constraints are met"]
SIM = [r"beat diterima|word diterima", r"Siklus clock", r"STATUS", r"BUBBLE|BACKPRESSURE"]


def keluaran_nb(rel, pola=None):
    """Teks keluaran (stdout) semua sel notebook Jupyter, opsional disaring dengan regex."""
    import json
    with open(os.path.join(BUKTI, rel), encoding="utf-8") as f:
        nb = json.load(f)
    out = []
    for c in nb["cells"]:
        for o in c.get("outputs", []):
            if o.get("output_type") == "stream" and o.get("name") == "stdout":
                out += "".join(o["text"]).splitlines()
    if pola:
        rx = [re.compile(p) for p in pola]
        out = [ln for ln in out if any(r.search(ln) for r in rx)]
    return out


def util_dedup(rel):
    seen, out = set(), []
    for ln in kutip(rel, UTIL):
        key = ln.split("|")[1].strip() if ln.startswith("|") else ln
        if key not in seen:
            seen.add(key)
            out.append(ln)
    return out



T2 = "tahap2/"


def kop(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#777777"))
    canvas.drawString(2 * cm, 1.2 * cm, "Laporan progress tahap 2 - YOLO26n murni di FPGA (KV260) - 23 Desember 2026")
    canvas.drawRightString(19 * cm, 1.2 * cm, f"Halaman {doc.page}")
    canvas.restoreState()


def grid_png(files, lebar=4.1 * cm):
    img = [Image(os.path.join(BUKTI, f), lebar, lebar) for f in files]
    baris = [img[i:i + 4] + [""] * (4 - len(img[i:i + 4])) for i in range(0, len(img), 4)]
    t = Table(baris, colWidths=[lebar + 0.15 * cm] * 4)
    t.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    return t


s = []

# ---- sampul -----------------------------------------------------------------
s += [Spacer(1, 3 * cm),
      P("Laporan Progress Tahap 2", "judul"),
      P("YOLO26n @320 murni di FPGA (AMD Kria KV260): layer 6-22 di PL dengan mesin INT8 terprogram", "sub"),
      Spacer(1, 0.4 * cm),
      P("<b>Pilihan desain (metode A vs B), verifikasi bertahap, implementasi, dan uji di board</b>", "sub"),
      Spacer(1, 1.2 * cm),
      P("Disusun oleh: Jose Luis Fernando Saragi", "sub"),
      P("Tanggal: 23 Desember 2026", "sub"),
      P("Lanjutan dari laporan progress 22 Desember 2026 (tahap 1: backbone + head di PL)", "sub"),
      Spacer(1, 1.5 * cm)]
s.append(tabel([
    ["Bagian", "Isi"],
    ["1", "Ringkasan hasil"],
    ["2", "Titik awal: kondisi setelah tahap 1"],
    ["3", "Perbandingan 1 - Streaming per layer vs mesin INT8 terprogram"],
    ["4", "Perbandingan 2 - Layer 6-22 di ARM (float) vs di PL (INT8), termasuk kalibrasi"],
    ["5", "Perbandingan 3 - MAC di fabric (LUT) vs di DSP48E2"],
    ["6", "Perbandingan 4 - Softmax attention: integer eksak vs pendekatan"],
    ["7", "Arsitektur mesin tahap 2"],
    ["8", "Verifikasi bertahap (golden, unit, mesin penuh)"],
    ["9", "Sintesis dan implementasi bitstream gabungan"],
    ["10", "Uji di board KV260: gambar -> kotak deteksi, murni FPGA"],
    ["11", "Keterbatasan dan langkah berikutnya"],
    ["Lampiran", "Daftar file bukti dan cara mengulang"],
], [2.5, 14.5]))
s.append(PageBreak())

# ---- 1 ringkasan ------------------------------------------------------------------
s.append(P("1. Ringkasan hasil", "h1"))
s.append(P("Tujuan tahap 2: memindahkan layer 6-22 YOLO26n (sisa backbone dan neck, termasuk dua blok attention "
           "C2PSA/PSABlock) dari ARM ke PL, supaya <b>seluruh perhitungan jaringan berjalan di FPGA</b>. Hasilnya:"))
s += L([
    "<b>Uji board lulus</b>: pada 7 gambar uji, keluaran pra-proses, backbone, layer 6-22, dan head di KV260 "
    "<b>bit-exact</b> dengan model integer di laptop (bagian 10).",
    "Layer 6-22 di PL butuh <b>19,95 ms</b> (1,99 juta siklus @ 100 MHz). Sebelumnya di ARM 221,5 ms, jadi "
    "sekitar <b>11x lebih cepat</b>. Waktu per frame turun dari 318 ms (~3,1 fps) menjadi <b>sekitar 110 ms (~9 fps)</b>.",
    "Satu mesin INT8 terprogram (99 instruksi) menjalankan 70 CONV, 18 ADD, 3 MAXPOOL5, dan 2 ATTN. Mesin memakai "
    "16.340 LUT, 355 DSP, dan 12 URAM.",
    "Bitstream gabungan (backbone + mesin tahap 2 + head) lolos timing 100 MHz: WNS +0,150 ns, LUT 96,6%.",
    "Akurasi jalur murni FPGA (model integer yang bit-exact dengan board, 97 gambar): F1 86,1. Jalur hibrida "
    "tahap 1 (layer 6-22 float di ARM): F1 87,1.",
])
s.append(tabel([
    ["Keputusan", "Metode A", "Metode B", "Dipilih", "Alasan utama (terukur)"],
    ["Bentuk akselerator L6-22", "Streaming, satu blok per layer (seperti L0-L5)", "Satu mesin terprogram",
     "Mesin terprogram", "Sisa tahap 1 hanya ~22 ribu LUT; bobot 16,2 Mbit tidak muat on-chip. Mesin: 16,3 ribu LUT"],
    ["Tempat layer 6-22", "ARM, numpy float32", "PL, INT8", "PL INT8",
     "221,5 ms -> 20,1 ms; F1 turun 1 poin (87,1 -> 86,1)"],
    ["Rentang kalibrasi neck", "Maksimum (p100)", "Persentil p99,99", "p100", "F1 86,1 vs 85,9 (head INT8)"],
    ["MAC larik 16x16", "Di fabric (LUT)", "Di DSP48E2 (use_dsp)", "DSP", "Unit CONV 24.754 -> 11.054 LUT"],
    ["Softmax attention", "Pendekatan / dibuang", "Integer eksak (LUT exp + bagi)", "Integer eksak",
     "Bit-exact 8/8, biaya 1.807 LUT dan 3,0 ms"],
], [2.8, 3.0, 2.8, 2.2, 6.2]))

# ---- 2 titik awal ------------------------------------------------------------------
s.append(P("2. Titik awal: kondisi setelah tahap 1", "h1"))
s.append(P("Tahap 1 menaruh backbone L0-L5 INT8 (kami) dan head INT8 (tim) dalam satu bitstream. Layer 6-22 "
           "dihitung di ARM Cortex-A53 dengan numpy float32. Uji end-to-end di board memberi waktu per frame berikut:"))
s.append(tabel([
    ["Pra-proses", "Backbone (FPGA)", "Layer 6-22 (ARM)", "Kuantisasi", "Head (FPGA)", "Total"],
    ["19,2 ms", "11,3 ms", "<b>221,5 ms (70%)</b>", "3,4 ms", "62,6 ms", "318 ms (~3,1 fps)"],
], [2.4, 2.6, 3.0, 2.2, 3.0, 3.8]))
s.append(Spacer(1, 4))
s.append(kotak("kria_board/uji_end_to_end.ipynb",
               keluaran_nb("kria_board/uji_end_to_end.ipynb", [r"^RATA", r"^STATUS"]),
               "tahap 1, waktu rata-rata end-to-end di board"))
s.append(P("Sumber daya yang tersisa setelah tahap 1 menentukan bentuk tahap 2:"))
s.append(kotak("integrasi/tahap1_impl_util.rpt",
               kutip("integrasi/tahap1_impl_util.rpt",
                     [r"^\| (CLB LUTs|Block RAM Tile|URAM|DSPs) +\|", r"Design State"]),
               "tahap 1 setelah routing"))
s.append(P("Sisa: sekitar 22 ribu LUT, 18,5 BRAM36, 32 URAM, 1.154 DSP. DSP berlimpah, LUT dan BRAM sempit."))

# ---- 3 streaming vs mesin -------------------------------------------------------------
s.append(CondPageBreak(8 * cm))
s.append(P("3. Perbandingan 1 - Streaming per layer vs mesin INT8 terprogram", "h1"))
s.append(P("<b>Metode A (streaming)</b> meniru backbone L0-L5: setiap layer punya blok RTL sendiri dengan bobot di ROM "
           "on-chip, data mengalir antarlayer. <b>Metode B (mesin terprogram)</b>: satu larik MAC dipakai bergantian "
           "oleh semua operasi; urutan operasi, alamat, dan parameter kuantisasi dibaca sebagai program dari DDR."))
s.append(tabel([
    ["Aspek", "A: streaming per layer", "B: mesin terprogram (dipilih)"],
    ["Bobot L6-22 (2,03 MB = 16,2 Mbit)", "Harus on-chip; sisa URAM 32 x 288 Kbit = 9,2 Mbit, tidak muat",
     "Di DDR, diambil per ubin 16 saluran keluaran lewat AXI"],
    ["LUT", "Backbone L0-L5 saja sudah 78 ribu LUT; L6-22 punya 70 CONV, jauh melebihi sisa 22 ribu",
     "16.340 LUT untuk seluruh L6-22 (terukur, bagian 9)"],
    ["Aktivasi", "Line buffer per layer di BRAM (BRAM sisa 18,5)", "URAM 375 KB (12 URAM), alokasi dihitung generator"],
    ["Ganti kalibrasi / bobot", "Build ulang bitstream (berjam-jam)", "Cukup tulis image program baru ke DDR"],
    ["Kecepatan", "Paling cepat (semua layer paralel)", "Layer dijalankan berurutan: 19,95 ms di board"],
], [3.4, 6.6, 7.0], sorot=[2, 4]))
s.append(Spacer(1, 4))
s.append(P("Metode A tidak muat di sisa chip, jadi B dipilih. Kecepatan B (20 ms) sudah jauh di bawah head (60 ms), "
           "jadi layer 6-22 tidak lagi menjadi bagian terlambat."))
s.append(kotak(T2 + "program_neck_eksekutor.log", baca(T2 + "program_neck_eksekutor.log")[:5],
               "generator program: jumlah instruksi, memori, image DDR"))

# ---- 4 ARM vs PL ---------------------------------------------------------------------------
s.append(CondPageBreak(8 * cm))
s.append(P("4. Perbandingan 2 - Layer 6-22 di ARM (float) vs di PL (INT8)", "h1"))
s.append(P("Memindahkan layer 6-22 ke PL berarti mengkuantisasi ke INT8 dengan aturan yang sama dengan backbone: "
           "bobot simetris per saluran, aktivasi asimetris per tensor (zero point dilipat ke bias), SiLU lewat LUT 256. "
           "Keluaran L16/L19/L22 langsung dalam skala masukan head tim, jadi head tidak diubah. Akurasi diukur di "
           "laptop terhadap YOLO26n float cabang one2one, 97 gambar (96 coco128 + gambar_tes), 307 deteksi acuan, "
           "conf > 0,25."))
s.append(tabel([
    ["Jalur", "Recall", "Presisi", "F1", "Waktu L6-22"],
    ["Layer 6-22 float + head float (acuan atas)", "92,2%", "95,3%", "93,7", "-"],
    ["Layer 6-22 INT8 + head float", "89,6%", "95,8%", "92,6", "-"],
    ["A: layer 6-22 float di ARM + head INT8 (tahap 1)", "87,9%", "86,3%", "87,1", "221,5 ms"],
    ["B: layer 6-22 INT8 di PL + head INT8 (tahap 2, murni FPGA)", "85,7%", "86,5%", "86,1", "20,1 ms"],
], [8.2, 2.0, 2.0, 1.6, 3.2], sorot=[4]))
s.append(Spacer(1, 4))
s.append(P("INT8 di layer 6-22 hanya menurunkan F1 sekitar 1 poin, sedangkan waktunya 11x lebih cepat. Galat "
           "terbesar tetap di head INT8 (93,7 -> 89,3 bila hanya head yang INT8, lihat laporan tahap 1)."))
s.append(kotak(T2 + "neck_int8_akurasi_p100.log",
               kutip(T2 + "neck_int8_akurasi_p100.log",
                     [r"^# python", r"^kalibrasi", r"^jalur float", r"^Acuan", r"^Deteksi", r"galat relatif",
                      r"^\s+(hibrid|neck8_hf|neck8_h8)\s+:"]),
               "akurasi layer 6-22 INT8, kalibrasi p100"))
s.append(CondPageBreak(6 * cm))
s.append(P("4.1 Rentang kalibrasi: maksimum vs persentil", "h2"))
s.append(P("Rentang aktivasi diambil dari 32 gambar coco128. Persentil memotong pencilan sehingga resolusi naik, "
           "tetapi nilai besar terpotong. Hasilnya hampir sama; maksimum (p100) sedikit lebih baik, jadi dipakai."))
s.append(tabel([
    ["Kalibrasi", "Neck INT8 + head float: F1", "Neck INT8 + head INT8: F1"],
    ["p100 (maksimum, dipilih)", "92,6", "86,1"],
    ["p99,99", "92,1", "85,9"],
], [6.0, 5.5, 5.5], sorot=[1]))
s.append(Spacer(1, 4))
s.append(kotak(T2 + "neck_int8_akurasi_p99.99.log",
               kutip(T2 + "neck_int8_akurasi_p99.99.log", [r"^kalibrasi", r"^\s+(neck8_hf|neck8_h8)\s+:"]),
               "kalibrasi p99,99"))

# ---- 5 DSP ---------------------------------------------------------------------------------
s.append(CondPageBreak(7 * cm))
s.append(P("5. Perbandingan 3 - MAC di fabric (LUT) vs di DSP48E2", "h1"))
s.append(P("Larik CONV 16x16 = 256 MAC INT8 per siklus. Pada sintesis pertama Vivado memetakan perkalian 8x8 ke "
           "fabric karena operandnya kecil, sehingga unit CONV memakai 24.754 LUT, lebih dari seluruh sisa LUT. "
           "Dengan atribut <font face='Courier'>use_dsp = \"yes\"</font> perkalian dipindah ke DSP48E2, sumber daya "
           "yang justru berlebih (sisa 1.154)."))
s.append(tabel([
    ["Unit t2_conv (sintesis OOC xck26, 100 MHz)", "LUT", "DSP", "Status"],
    ["A: MAC di fabric (bawaan Vivado)", "24.754", "-", "Tidak muat di sisa ~22 ribu LUT"],
    ["B: MAC di DSP48E2 (use_dsp, dipilih)", "11.054 (logika 6.208, LUTRAM 4.736)", "288", "WNS +5,26 ns"],
], [6.6, 4.6, 1.6, 4.2], sorot=[2]))
s.append(Spacer(1, 4))
s.append(P("Catatan: angka metode A berasal dari catatan kerja; laporan Vivado run tersebut tidak disimpan. "
           "Laporan metode B:", "cap"))
s.append(kotak(T2 + "sintesis_t2_conv_util.txt",
               kutip(T2 + "sintesis_t2_conv_util.txt",
                     [r"Design State", r"^\| (CLB LUTs\*?|  LUT as Logic|    LUT as Distributed RAM|DSPs) +\|"]),
               "t2_conv dengan use_dsp"))

# ---- 6 softmax -------------------------------------------------------------------------------
s.append(CondPageBreak(7 * cm))
s.append(P("6. Perbandingan 4 - Softmax attention: integer eksak vs pendekatan", "h1"))
s.append(P("Attention (C2PSA di L10, PSABlock di L22) adalah bagian yang paling sering disederhanakan di akselerator "
           "FPGA: softmax diganti fungsi lain, attention diaproksimasi, atau dijalankan di CPU. Kami memilih softmax "
           "integer yang mengikuti model: S = q.k, maksimum per baris, exp lewat LUT 256 (langkah 1/16 logit), satu "
           "pembagian per baris (pembagi berurutan 32 siklus), probabilitas u15, lalu o = sum v.p."))
s.append(tabel([
    ["Aspek", "Pendekatan / dibuang", "Integer eksak (dipilih)"],
    ["Kesetiaan ke model", "Mengubah fungsi; perlu fine-tune ulang", "Sama dengan model integer (bit-exact 8/8)"],
    ["Biaya", "Lebih kecil", "1.807 LUT, 39 DSP, 0,5 BRAM (sintesis OOC)"],
    ["Waktu", "Lebih cepat", "150.625 siklus per ATTN = 1,5 ms; dua ATTN 3,0 ms"],
], [3.4, 6.0, 7.6]))
s.append(Spacer(1, 4))
s.append(P("Biaya ini kecil (11% LUT mesin, 15% waktu mesin), jadi attention tidak perlu dikorbankan. Ini sejalan "
           "dengan klaim kebaruan di laporan tahap 1: SiLU dan attention C2PSA tetap eksak (tidak diganti ReLU atau "
           "diaproksimasi)."))
s.append(kotak(T2 + "modelsim_t2_attn_4gambar.log",
               kutip(T2 + "modelsim_t2_attn_4gambar.log", [r"LULUS ", r"RINGKASAN", r"STATUS"]),
               "unit attention, 4 gambar"))

# ---- 7 arsitektur ----------------------------------------------------------------------------
s.append(PageBreak())
s.append(P("7. Arsitektur mesin tahap 2", "h1"))
s.append(Preformatted(
    "  DDR: image program (instruksi 12,7 KB, parameter requant 53 KB, LUT 18 KB, bobot 2,03 MB)\n"
    "       P3 (L4) dan L5 dari DMA backbone  |  image masukan head P3/P4/P5 (11.200 word) keluar\n"
    "           ^ |  AXI4 master 128 bit, 40 bit alamat (HP1), burst INCR <= 16 beat, maks 8 baca tertunda\n"
    "           | v\n"
    "  [pengurut]: ambil instruksi (8 beat) -> dekode -> jalankan unit -> ... -> END\n"
    "      |-- t2_conv : larik MAC sistolik 16x16 (256 DSP), bobot per ubin 16 oc di 16 bank LUTRAM,\n"
    "      |             4 unit requant bergiliran, LUT SiLU 256 per oc\n"
    "      |-- t2_elt  : ADD (2 masukan, 2 pengali, 1 geser) dan MAXPOOL5 (padding -128)\n"
    "      |-- t2_attn : QK, softmax integer, AV\n"
    "      '-- LOAD / STORE : DDR <-> memori aktivasi\n"
    "  t2_mem: 24.576 x 128 bit di URAM (16 kanal int8 per word, urutan HWC)\n"
    "  AXI-Lite (0xA102_0000): start, status, alamat IMG/REG0/REG1/REG2, penghitung siklus, PC", st["kode"]))
s.append(Spacer(1, 6))
s.append(P("Upsample 2x dan concat tidak punya unit sendiri: CONV membaca beberapa segmen masukan (skala tiap "
           "segmen dilipat ke bobot) dengan bit <font face='Courier'>up</font> untuk alamat nearest 2x. Split saluran "
           "lewat offset ubin. Jadi 95 operasi model menjadi 93 operasi hitung + 2 LOAD + 3 STORE + END = 99 instruksi."))
s.append(tabel([
    ["Instruksi", "Jumlah", "Isi"],
    ["CONV", "70", "1x1 (206 M MAC), 3x3 s1 (89 M), 3x3 s2 (59 M), depthwise 3x3 (0,2 M); total 354 M MAC"],
    ["ADD", "18", "Residual Bottleneck / PSABlock"],
    ["MAXPOOL5", "3", "SPPF (L9)"],
    ["ATTN", "2", "L10 dan L22: 2 kepala, N = 100 posisi, key_dim 32, head_dim 64"],
    ["LOAD / STORE / END", "2 / 3 / 1", "Ambil L4, L5 dari DMA backbone; simpan P3/P4/P5 untuk head"],
], [3.4, 2.0, 11.6]))
s.append(Spacer(1, 4))
s.append(P("Format instruksi: 32 word; word 0 = op | k&lt;&lt;4 | s&lt;&lt;8 | dw&lt;&lt;12 | nseg&lt;&lt;16, diikuti "
           "referensi tensor (alamat dasar, lebar saluran, offset ubin, jumlah ubin, bit up, ukuran HxW). Program "
           "dibuat otomatis oleh <font face='Courier'>scripts/int8/prog_neck.py</font> dari model integer."))
s.append(kotak(T2 + "program_neck_gambar_tes.txt", baca(T2 + "program_neck_gambar_tes.txt")[:18],
               "awal daftar program (L6)"))
s.append(tabel([
    ["Offset AXI-Lite", "Isi"],
    ["0x00", "Tulis bit0 = start"],
    ["0x04", "Status: bit0 sibuk, bit1 selesai (lengket), bit2 galat AXI"],
    ["0x08 / 0x10 / 0x18 / 0x20 (lo, +4 hi)", "IMG (image program), REG0 (L4/P3), REG1 (L5), REG2 (image head)"],
    ["0x28 - 0x38", "Penghitung siklus: total, CONV, ADD/MAXPOOL5, ATTN, lain (instruksi, LOAD, STORE)"],
    ["0x3C", "PC terakhir"],
], [5.4, 11.6]))

# ---- 8 verifikasi ------------------------------------------------------------------------------
s.append(PageBreak())
s.append(P("8. Verifikasi bertahap", "h1"))
s.append(P("Setiap lapisan diverifikasi terhadap golden dari model integer Python sebelum lapisan berikutnya dibangun. "
           "Data uji memakai layer asli YOLO26n dari gambar nyata, bukan data acak."))
s.append(tabel([
    ["Langkah", "Yang diuji", "Hasil", "Waktu @ 100 MHz"],
    ["1. Generator program", "Eksekutor yang hanya membaca image terenkode vs model integer",
     "93/93 operasi bit-exact", "-"],
    ["2. t2_conv", "70 CONV asli, aliran bobot dijeda acak 20%", "70/70 bit-exact",
     "15,9 ms (efisiensi ~87% dari ideal 13,8 ms)"],
    ["3. t2_elt", "18 ADD + 3 MAXPOOL5", "21/21 bit-exact", "0,92 ms"],
    ["4. t2_attn", "2 ATTN x 4 gambar", "8/8 bit-exact", "1,5 ms per ATTN"],
    ["5-6. t2_mesin penuh", "Program 99 instruksi lewat AXI-Lite, model DDR ready acak 75%",
     "Image head 11.200/11.200 word, galat protokol 0", "20,33 ms"],
    ["6. t2_mesin penuh", "Gambar coco128 lain, DDR hanya siap 40%", "11.200/11.200 word", "22,17 ms"],
], [3.2, 6.0, 4.2, 3.6]))
s.append(Spacer(1, 4))
s.append(kotak(T2 + "modelsim_t2_conv_semua.log",
               kutip(T2 + "modelsim_t2_conv_semua.log", [r"^# ", r"LULUS \S+/L(6_cv1|7|22_cv2) ",
                                                         r"RINGKASAN", r"^STATUS", r"total siklus"]),
               "unit CONV, 70 instruksi (sebagian baris)"))
s.append(kotak(T2 + "modelsim_t2_elt_semua.log",
               kutip(T2 + "modelsim_t2_elt_semua.log", [r"LULUS .*(L6_m0_m0_add|L9_mp0|L22_m0_1_add2)", r"RINGKASAN",
                                                        r"# STATUS"]),
               "unit ADD / MAXPOOL5 (sebagian baris)"))
s.append(kotak(T2 + "modelsim_t2_mesin_gambar_tes_pr75.log",
               kutip(T2 + "modelsim_t2_mesin_gambar_tes_pr75.log", [r"^# status", r"^# siklus", r"^# image head",
                                                                    r"^# STATUS"]),
               "mesin penuh, gambar_tes, DDR siap 75%"))
s.append(kotak(T2 + "modelsim_t2_mesin_coco650_pr40.log",
               kutip(T2 + "modelsim_t2_mesin_coco650_pr40.log", [r"^# status", r"^# siklus", r"^# image head",
                                                                 r"^# STATUS"]),
               "mesin penuh, coco128 000000000650, DDR siap 40%"))
s.append(P("Sebelum ke board, notebook board juga dijalankan di laptop dengan pustaka pynq tiruan "
           "(<font face='Courier'>kria/tahap2/uji_notebook_t2_tiruan.py</font>): 7/7 gambar bit-exact di semua tahap."))

# ---- 9 implementasi ------------------------------------------------------------------------------
s.append(PageBreak())
s.append(P("9. Sintesis dan implementasi bitstream gabungan", "h1"))
s.append(P("9.1 Sintesis mesin (out-of-context, xck26, 100 MHz)", "h2"))
s.append(tabel([
    ["Blok", "LUT", "FF", "DSP", "URAM", "BRAM36"],
    ["Pengurut + AXI", "1.205", "1.582", "6", "-", "-"],
    ["t2_conv", "11.294", "5.834", "288", "-", "-"],
    ["t2_elt", "2.250", "1.645", "22", "-", "-"],
    ["t2_attn", "1.782", "1.683", "39", "-", "0,5"],
    ["<b>t2_mesin total</b>", "<b>16.532</b>", "<b>10.744</b>", "<b>355</b>", "<b>12</b>", "<b>0,5</b>"],
], [5.0, 2.4, 2.4, 2.4, 2.4, 2.4], sorot=[5]))
s.append(Spacer(1, 4))
s.append(kotak(T2 + "sintesis_t2_mesin_util_hier.txt",
               kutip(T2 + "sintesis_t2_mesin_util_hier.txt",
                     [r"\|\s+Instance\s+\|", r"^\|\s+(t2_mesin|\(t2_mesin\)|u_\w+)\s"]),
               "pemakaian per unit"))
s.append(kotak(T2 + "sintesis_t2_mesin_timing.txt",
               kutip(T2 + "sintesis_t2_mesin_timing.txt", TIM, konteks_wns=True)[:4], "timing sintesis mesin"))
s.append(P("9.2 Bitstream gabungan: backbone + mesin tahap 2 + head", "h2"))
s.append(P("Block design tahap 1 ditambah <font face='Courier'>yolo_t2</font> (pembungkus Verilog "
           "<font face='Courier'>rtl/tahap2/t2_mesin_top.v</font>): AXI-Lite di 0xA102_0000, AXI4 master ke DDR lewat "
           "port HP1 128 bit (backbone dan DMA tetap di HP0). Build batch "
           "<font face='Courier'>kria/tahap2/bangun_gabungan_t2.tcl</font>. Karena chip hampir penuh, routing butuh "
           "sekitar 3,5 jam; WNS setelah placement -0,207 ns, menjadi positif setelah phys_opt."))
s.append(tabel([
    ["", "LUT", "FF", "BRAM36", "URAM", "DSP", "WNS / WHS", "Daya"],
    ["Tahap 1", "95.193 (81,3%)", "76.909", "125,5", "32", "94", "+0,452 / +0,010 ns", "4,22 W"],
    ["Tahap 2 (gabungan)", "113.151 (96,6%)", "89.188 (38,1%)", "126 (87,5%)", "44", "449", "+0,150 / +0,010 ns",
     "4,40 W"],
], [3.0, 2.6, 2.2, 2.0, 1.2, 1.2, 2.8, 2.0], sorot=[2]))
s.append(Spacer(1, 4))
s.append(tabel([
    ["Blok di bitstream gabungan", "LUT", "URAM", "DSP"],
    ["yolo_t2 (mesin tahap 2)", "16.340", "12", "355"],
    ["yolo_bb (backbone L0-L5)", "78.108", "0", "-"],
    ["yolo_head (head tim)", "10.994", "32", "-"],
    ["axi_dma_0 / axi_dma_1", "1.369 / 937", "0", "0"],
], [7.0, 3.6, 3.0, 3.4]))
s.append(Spacer(1, 4))
s.append(kotak(T2 + "impl_gabungan_t2_util.txt",
               kutip(T2 + "impl_gabungan_t2_util.txt",
                     [r"Design State", r"^\| (CLB LUTs|CLB Registers|Block RAM Tile|URAM|DSPs) +\|"])[:7],
               "gabungan setelah routing"))
s.append(kotak(T2 + "impl_gabungan_t2_util_hier.txt",
               kutip(T2 + "impl_gabungan_t2_util_hier.txt",
                     [r"\|\s+Instance\s+\|", r"^\|     (yolo_t2|yolo_bb|yolo_head|axi_dma_0|axi_dma_1|axi_smc\w*) "]),
               "pemakaian per blok setelah routing"))
s.append(kotak(T2 + "impl_gabungan_t2_timing.txt",
               kutip(T2 + "impl_gabungan_t2_timing.txt", TIM, konteks_wns=True)[:4], "timing setelah routing 100 MHz"))
s.append(kotak(T2 + "impl_gabungan_t2_power.txt",
               kutip(T2 + "impl_gabungan_t2_power.txt", [r"Total On-Chip Power", r"^\| Dynamic", r"Device Static"]),
               "perkiraan daya"))

# ---- 10 board ------------------------------------------------------------------------------------
s.append(PageBreak())
s.append(P("10. Uji di board KV260: gambar -> kotak deteksi, murni FPGA", "h1"))
s.append(P("Notebook <font face='Courier'>uji_murni_fpga.ipynb</font> (dibuat oleh "
           "<font face='Courier'>kria/tahap2/buat_notebook_t2.py</font>) memuat <font face='Courier'>yolo_t2.bit</font> "
           "di KV260 lab (PYNQ, clock PL 100 MHz) dan menjalankan 7 gambar uji. Setiap tahap dibandingkan dengan "
           "model integer laptop."))
s.append(tabel([
    ["Tahap", "Di mana", "Isi"],
    ["1. Pra-proses", "PS (numpy)", "Letterbox 320x320 -> int8"],
    ["2. Backbone L0-L5 INT8", "FPGA (axi_dma_0/1)", "P3 40x40x128 dan L5 20x20x128 ke DDR"],
    ["3. Layer 6-22 INT8", "FPGA (mesin tahap 2, HP1)", "Membaca P3/L5 langsung dari buffer DMA, menulis image head ke DDR"],
    ["4. Salin image head", "PS", "DDR -> RAM aktivasi head lewat AXI-Lite (pemindahan data saja)"],
    ["5. Head INT8 tim", "FPGA (AXI-Lite)", "24 conv, decode box, sigmoid, top-k 100"],
    ["6. Pasca-proses", "PS", "Ambang skor 0,25, koordinat letterbox -> gambar asli"],
], [3.6, 4.2, 9.2]))
s.append(Spacer(1, 6))
s.append(KeepTogether([tabel([
    ["Pemeriksaan (7 gambar)", "Hasil di board"],
    ["Pra-proses vs laptop", "Bit-exact 7/7"],
    ["Backbone vs model integer", "Bit-exact 7/7"],
    ["Layer 6-22 (image masukan head) vs model integer", "Bit-exact 7/7 (beda 0 byte)"],
    ["Baris keluaran head vs model integer", "Bit-exact 7/7"],
    ["Status notebook", "STATUS MURNI FPGA: LULUS"],
], [9.0, 8.0], sorot=[1, 2, 3, 4, 5])]))
s.append(Spacer(1, 6))
s.append(P("<b>Waktu per frame</b> (rata-rata 7 gambar), dibandingkan dengan tahap 1:"))
s.append(tabel([
    ["Tahap", "Tahap 1 (L6-22 di ARM)", "Tahap 2 (murni FPGA)", "Perubahan"],
    ["Pra-proses (PS)", "19,2 ms", "17,0 ms", "-"],
    ["Backbone (FPGA)", "11,3 ms", "9,4 ms", "-"],
    ["Layer 6-22", "221,5 ms (ARM float)", "<b>20,1 ms (PL INT8)</b>", "11x lebih cepat"],
    ["Kuantisasi / salin image head", "3,4 ms", "3,5 ms", "-"],
    ["Head (FPGA)", "62,6 ms", "60,3 ms (inti 54,43 ms)", "-"],
    ["<b>Total</b>", "<b>318 ms (~3,1 fps)</b>", "<b>110 ms (~9 fps)</b>", "<b>2,9x lebih cepat</b>"],
], [4.6, 4.2, 4.6, 3.6], sorot=[3, 6]))
s.append(Spacer(1, 4))
s.append(P("Pengulangan 20 frame berturut-turut memberi rata-rata 146,6 ms (~6,8 fps). Selisih sekitar 37 ms terhadap "
           "jumlah tahap di atas berada di luar lima tahap yang diukur (kemungkinan overhead Python); belum diukur rinci."))
s.append(P("<b>Simulasi vs board.</b> Penghitung siklus di mesin memberi rincian waktu layer 6-22 langsung dari hardware:"))
s.append(tabel([
    ["", "Total", "CONV", "ADD/MAXPOOL5", "ATTN", "Lain"],
    ["Simulasi (gambar_tes, DDR siap 75%)", "2.032.801 (20,33 ms)", "1.599.593", "92.339", "302.058", "38.811"],
    ["Board (gambar_tes)", "1.994.776 (19,95 ms)", "1.565.628", "92.339", "302.058", "34.751"],
], [5.2, 3.4, 2.2, 2.2, 2.0, 2.0], sorot=[2]))
s.append(Spacer(1, 4))
s.append(P("ADD/MAXPOOL5 dan ATTN sama persis siklusnya; CONV dan LOAD/STORE sedikit lebih cepat di board karena "
           "DDR nyata lebih sering siap daripada model 75% di simulasi."))
s.append(kotak(T2 + "board_murni_fpga.txt",
               kutip(T2 + "board_murni_fpga.txt",
                     [r"^clock PL", r"^\d+ gambar", r"^ID head", r"^status mesin", r"^\[\d\]",
                      r"bit-exact:", r"siklus mesin", r"^={5}", r"^(pra|backbone|neck|head)\s+:", r"^RATA",
                      r"^STATUS", r"^20 frame"], maks=40),
               "keluaran notebook murni FPGA di board"))
s.append(KeepTogether([grid_png([T2 + f"board_t2_{n}.png" for n in
                                 ["gambar_tes", "000000000036", "000000000042", "000000000049", "000000000061",
                                  "000000000071", "000000000074"]]),
                       P("Hasil deteksi murni FPGA di board pada 7 gambar uji (gambar letterbox 320x320, kotak digambar "
                         "oleh notebook). Sumber: <font face='Courier'>catatan/bukti/tahap2/board_t2_*.png</font>",
                         "cap")]))

# ---- 11 keterbatasan --------------------------------------------------------------------------------
s.append(CondPageBreak(8 * cm))
s.append(P("11. Keterbatasan dan langkah berikutnya", "h1"))
s += L([
    "<b>Head sekarang paling lambat</b> (60,3 ms dari 110 ms). Percepatan head milik tim perlu dibahas bersama.",
    "<b>Chip hampir penuh</b> (LUT 96,6%). Opsi B: L0-L5 juga dijalankan oleh mesin tahap 2, sehingga blok backbone "
    "streaming (78 ribu LUT) bisa dilepas dan LUT lega untuk percepatan.",
    "<b>Akurasi</b> jalur murni FPGA F1 86,1; galat terbesar dari head INT8. Kalibrasi head dengan lebih banyak gambar "
    "(sebaiknya data aplikasi) tanpa mengubah RTL, lalu QAT bila perlu.",
    "Salin image head (3,5 ms) masih lewat PS karena head tim hanya punya port AXI-Lite. Sambungan langsung mesin -> "
    "RAM head butuh perubahan di head dan harus disepakati tim.",
    "Overhead Python sekitar 37 ms per frame pada pengulangan; bisa dikurangi dengan interrupt dan buffer tetap.",
    "Pengukuran mAP COCO val2017 dengan model integer (bit-exact dengan board), dan alur yang sama untuk Zybo Z7-10.",
])

# ---- lampiran -----------------------------------------------------------------------------------------
s.append(PageBreak())
s.append(P("Lampiran - Daftar file bukti dan cara mengulang", "h1"))
ket = {
    "program_neck": "Generator program L6-22 (instruksi, image DDR, eksekutor acuan)",
    "neck_int8_akurasi": "Akurasi layer 6-22 INT8, 97 gambar (laptop)",
    "modelsim_t2_conv": "ModelSim unit CONV, 70 instruksi",
    "modelsim_t2_elt": "ModelSim unit ADD / MAXPOOL5, 21 instruksi",
    "modelsim_t2_attn": "ModelSim unit attention, 8 instruksi",
    "modelsim_t2_mesin": "ModelSim mesin penuh L6-22",
    "sintesis_t2": "Laporan sintesis Vivado (OOC)",
    "impl_gabungan_t2": "Laporan Vivado bitstream gabungan setelah routing",
    "board_murni_fpga": "Keluaran notebook di board KV260",
    "board_t2_": "Gambar hasil deteksi di board KV260",
}
rows = [["File (catatan/bukti/tahap2/)", "Isi"]]
for f in sorted(os.listdir(os.path.join(BUKTI, "tahap2"))):
    rows.append([f"<font face='Courier' size='7'>{f}</font>",
                 next((v for k, v in ket.items() if f.startswith(k)), "")])
s.append(tabel(rows, [8.5, 8.5]))
s.append(Spacer(1, 8))
s.append(P("Perintah untuk mengulang (dari root repo):"))
s.append(Preformatted(
    "python kria/e2e/uji_neck_int8.py --dir <coco128>/images/train2017 --pct 100   # akurasi L6-22 INT8\n"
    "python kria/e2e/buat_program_neck.py --image assets/gambar_tes.jpeg --out <folder>   # program + golden\n"
    "python kria/e2e/siapkan_uji_rtl_t2.py --out <folder> --semua                        # data uji unit\n"
    "vsim -c -do \"set DAFTAR <folder>/daftar.txt; do sim/run_sim_t2_conv.do\"           # juga _elt, _attn\n"
    "vsim -c -do \"set DIR <folder>; do sim/run_sim_t2_mesin.do\"                        # mesin penuh\n"
    "vivado -mode batch -source kria/tahap2/bangun_gabungan_t2.tcl                     # bitstream gabungan\n"
    "python kria/tahap2/siapkan_t2_board.py --out <folder board>                        # paket board\n"
    "python kria/tahap2/uji_notebook_t2_tiruan.py                                       # uji notebook (pynq tiruan)\n"
    "python catatan/laporan/buat_laporan_tahap2.py                                      # membuat ulang PDF ini",
    st["kode"]))

doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                        bottomMargin=1.8 * cm, title="Laporan progress tahap 2 - YOLO26n murni di FPGA",
                        author="Jose Luis Fernando Saragi", subject="Layer 6-22 di PL, uji murni FPGA", creator="")
doc.build(s, onFirstPage=kop, onLaterPages=kop)
print("Tersimpan:", OUT)
