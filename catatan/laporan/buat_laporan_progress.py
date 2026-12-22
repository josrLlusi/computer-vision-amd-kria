"""
buat_laporan_progress.py - Membuat PDF laporan progress (perbandingan pilihan desain + bukti).

Semua kutipan bukti dibaca langsung dari file di catatan/bukti/ (log ModelSim/xsim, laporan
Vivado, log skrip Python), jadi isi kotak bukti = isi file asli.

Jalankan dari root repo:
  python catatan/laporan/buat_laporan_progress.py
Keluaran: catatan/laporan/laporan_progress_2026-12-22.pdf
"""
import os
import re

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (KeepTogether, PageBreak, Paragraph, Preformatted, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BUKTI = os.path.join(ROOT, "catatan", "bukti")
OUT = os.path.join(HERE, "laporan_progress_2026-12-22.pdf")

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


def util_dedup(rel):
    seen, out = set(), []
    for ln in kutip(rel, UTIL):
        key = ln.split("|")[1].strip() if ln.startswith("|") else ln
        if key not in seen:
            seen.add(key)
            out.append(ln)
    return out


# ---------------------------------------------------------------------------
# Isi
# ---------------------------------------------------------------------------
def kop(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#777777"))
    canvas.drawString(2 * cm, 1.2 * cm, "Laporan progress - akselerator YOLO26n di FPGA (KV260) - 22 Desember 2026")
    canvas.drawRightString(19 * cm, 1.2 * cm, f"Halaman {doc.page}")
    canvas.restoreState()


s = []

# ---- sampul -----------------------------------------------------------------
s += [Spacer(1, 3 * cm),
      P("Laporan Progress", "judul"),
      P("Akselerator YOLO26n 100% di FPGA (AMD Kria KV260)", "sub"),
      Spacer(1, 0.4 * cm),
      P("<b>Perbandingan pilihan desain (metode A vs B) beserta bukti simulasi dan sintesis</b>", "sub"),
      Spacer(1, 1.2 * cm),
      P("Disusun oleh: Jose Luis Fernando Saragi", "sub"),
      P("Tanggal: 22 Desember 2026", "sub"),
      Spacer(1, 1.5 * cm)]
s.append(tabel([
    ["Bagian", "Isi"],
    ["1", "Ringkasan keputusan desain"],
    ["2", "Lingkungan uji dan cara mengukur"],
    ["3", "Perbandingan 1 - Format angka: Q16.16 vs INT8"],
    ["4", "Perbandingan 2 - Conv tanpa pipeline vs pipeline (target 100 MHz)"],
    ["5", "Perbandingan 3 - Penyimpanan bobot: ROM per bobot vs ROM ber-word lebar"],
    ["6", "Perbandingan 4 - Aktivasi INT8: simetris vs asimetris (zero point)"],
    ["7", "Perbandingan 5 - Kalibrasi skala: per gambar vs tetap"],
    ["8", "Hasil integrasi saat ini (bitstream KV260) dan cakupan verifikasi"],
    ["9", "Prioritas tim, keterbatasan, dan langkah berikutnya"],
    ["Lampiran", "Daftar file bukti dan cara mengulang"],
], [2.5, 14.5]))
s.append(PageBreak())

# ---- 1 ringkasan ---------------------------------------------------------------
s.append(P("1. Ringkasan keputusan desain", "h1"))
s.append(P("Setiap pilihan di bawah diambil berdasarkan pengukuran, bukan perkiraan. Baris hijau di setiap "
           "tabel perbandingan menandai pilihan yang dipakai. Angka diambil dari log simulasi dan laporan Vivado "
           "yang dikutip di setiap bagian."))
s.append(tabel([
    ["Keputusan", "Metode A", "Metode B", "Dipilih", "Alasan utama (terukur)"],
    ["Format angka", "Q16.16 (32 bit)", "INT8", "INT8 (Q16.16 jadi acuan)",
     "Backbone 640 Q16.16 butuh 549% LUT K26 (tidak muat); INT8 72% LUT, 6% DSP"],
    ["Pipeline Conv", "MAC + SiLU 1 siklus", "Pipeline 10-13 tahap", "Pipeline",
     "WNS -12,4 ns -> +1,2 ns di 100 MHz; siklus backbone 64x64 -25%"],
    ["Penyimpanan bobot", "ROM per bobot", "ROM ber-word lebar", "ROM lebar",
     "BRAM layer 0: 32 -> 1 tile, hasil tetap bit-exact"],
    ["Format aktivasi INT8", "Simetris", "Asimetris (zero point)", "Asimetris",
     "Galat P3 26,1% -> 14,3%; presisi deteksi 90,1% -> 94,5%; biaya +5 LUT"],
    ["Kalibrasi skala", "Per gambar", "Tetap (32 gambar)", "Tetap",
     "Satu-satunya yang mungkin di FPGA; hasil deteksi hampir sama dengan per gambar"],
], [2.6, 2.6, 2.8, 2.8, 6.2]))
s.append(Spacer(1, 6))
s.append(P("<b>Status terkini.</b> Backbone YOLO26n layer 0-5 versi INT8 sudah menjadi bitstream KV260 yang lolos "
           "timing 100 MHz (LUT 76%, BRAM 90%, DSP 6%). RTL lulus bit-exact di ModelSim, dan netlist hasil sintesis "
           "dicek per blok di xsim. Uji di board belum dilakukan karena akses ke board hanya dari kampus."))

# ---- 2 lingkungan ----------------------------------------------------------------
s.append(P("2. Lingkungan uji dan cara mengukur", "h1"))
s.append(tabel([
    ["Hal", "Keterangan"],
    ["Target", "AMD Kria KV260 (SOM K26, xck26-sfvc784-2LV-c): 117.120 LUT, 234.240 FF, 144 BRAM36, "
               "64 URAM, 1.248 DSP"],
    ["Model", "YOLO26n (Ultralytics), BatchNorm dilebur ke Conv, masukan 640x640"],
    ["Simulasi RTL", "ModelSim Intel FPGA Starter 2020.1, testbench self-checking dengan golden dari Python"],
    ["Sintesis dan netlist", "Vivado 2026.1; simulasi netlist pasca-sintesis dengan xsim (unisims)"],
    ["Data kalibrasi/uji", "coco128: 32 gambar kalibrasi, 96 gambar uji lain + 3 gambar contoh (99 gambar uji)"],
], [3.5, 13.5]))
s.append(Spacer(1, 6))
s.append(P("Istilah pengukuran:"))
s += L([
    "<b>Bit-exact</b>: setiap byte keluaran RTL sama persis dengan model integer di Python (golden). "
    "Uji dijalankan dengan jeda masukan acak (BUBBLE) dan tahanan keluaran acak (BACKPRESSURE), minimal 2 frame.",
    "<b>Galat relatif</b>: ||y_FPGA - y_float|| / ||y_float|| terhadap keluaran layer PyTorch float.",
    "<b>Recall / presisi terhadap float</b>: deteksi model float sebagai acuan. Satu deteksi dihitung cocok bila "
    "IoU > 0,5 dan kelasnya sama. Layer 6-23 tetap float, layer 4 (P3) dan 5 diganti hasil model integer "
    "yang bit-exact dengan RTL.",
])
s.append(PageBreak())

# ---- 3 Q16 vs INT8 ----------------------------------------------------------------
s.append(P("3. Perbandingan 1 - Format angka: Q16.16 vs INT8", "h1"))
s.append(P("<b>Metode A, Q16.16</b>: bilangan fixed-point 32 bit (16 bit pecahan). <b>Metode B, INT8</b>: bobot int8 "
           "per saluran, aktivasi int8 per tensor, akumulator 32 bit, requant dengan pengali 16 bit dan geser, "
           "SiLU lewat tabel 256 entri. Keduanya memakai arsitektur streaming dan paralelisme (PAR) yang sama."))
s.append(P("3.1 Presisi (backbone L0-L5, gambar uji 640x640)", "h2"))
s.append(tabel([
    ["Format", "Galat relatif P3 (layer 4)", "Galat relatif layer 5", "Keterangan"],
    ["Q16.16", "0,033%", "0,020%", "Praktis identik dengan float"],
    ["INT8 (skema akhir)", "12,4%", "6,7%", "Deteksi akhir: recall 94,5%, presisi 94,5% thd float (99 gambar)"],
], [3.3, 3.8, 3.4, 6.5], sorot=[2]))
s.append(Spacer(1, 4))
s.append(kotak("backbone_q16/presisi_q16_vs_float_640.log", kutip("backbone_q16/presisi_q16_vs_float_640.log",
                                                                   [r"Q16\.16 vs float", r"Input"]), "presisi Q16.16"))
s.append(kotak("backbone_int8/presisi_int8_asimetris_vs_float_640.log",
               kutip("backbone_int8/presisi_int8_asimetris_vs_float_640.log", [r"^  L\d", r"Kalibrasi", r"layer"]),
               "presisi INT8"))
s.append(P("3.2 Efisiensi (sintesis backbone L0-L5 640x640, K26, PAR sama)", "h2"))
s.append(tabel([
    ["Sumber daya", "Q16.16", "INT8", "Kapasitas K26"],
    ["LUT", "642.713 (549%)", "83.818 (72%)", "117.120"],
    ["FF", "240.331 (103%)", "57.252 (24%)", "234.240"],
    ["BRAM36", "85,5 (59%)", "126 (87,5%)", "144"],
    ["DSP", "1.248 (100%)", "72 (6%)", "1.248"],
    ["Bobot seluruh YOLO26n", "77,1 Mbit", "19,3 Mbit", "24,2 Mbit on-chip (BRAM+URAM)"],
], [4.2, 4.2, 4.2, 4.4], sorot=None))
s.append(Spacer(1, 4))
s.append(kotak("backbone_q16/util_backbone_q16_640_k26.rpt", util_dedup("backbone_q16/util_backbone_q16_640_k26.rpt"),
               "Q16.16"))
s.append(kotak("backbone_int8/util_backbone_int8_640_k26.rpt",
               util_dedup("backbone_int8/util_backbone_int8_640_k26.rpt"), "INT8"))
s.append(P("<b>Analisis.</b> Satu perkalian 32x32 bit memakan sekitar 4 DSP. Backbone Q16.16 butuh ratusan pengali "
           "paralel, sehingga DSP habis (100%) dan sisanya jatuh ke LUT (549%). Perkalian 8x8 bit cukup dibuat di LUT "
           "atau satu DSP. INT8 lebih kasar (galat 12,4% vs 0,033%), tetapi pada deteksi akhir sekitar 94,5% deteksi "
           "tetap sama dengan float."))
s.append(P("<b>Keputusan:</b> INT8 untuk hardware, karena hanya INT8 yang muat di K26 pada kecepatan yang sama. "
           "Q16.16 tetap dipertahankan sebagai acuan presisi dan untuk memverifikasi arsitektur."))
s.append(PageBreak())

# ---- 4 pipeline ----------------------------------------------------------------
s.append(P("4. Perbandingan 2 - Conv tanpa pipeline vs pipeline", "h1"))
s.append(P("<b>Metode A</b>: akumulasi MAC dan SiLU (Q16.16: perkalian, interpolasi tabel sigmoid, perkalian x*sig) "
           "selesai dalam satu siklus clock. <b>Metode B</b>: jalur yang sama dipecah menjadi 13 tahap register "
           "(INT8: 10 tahap). Masukan tetap boleh mengalir selama piksel sebelumnya masih di dalam pipeline. "
           "Data: bitstream KV260 layer 0 (640x640, 3->16 saluran) di 100 MHz."))
s.append(tabel([
    ["", "Tanpa pipeline", "Pipeline"],
    ["WNS pada 100 MHz", "-12,386 ns (GAGAL, maks. sekitar 44 MHz)", "+1,215 ns (LOLOS, sekitar 114 MHz)"],
    ["LUT", "19.737", "11.465"],
    ["FF", "8.832", "14.550"],
    ["DSP", "120", "228"],
    ["BRAM36", "5", "31,5 (tabel sigmoid jadi BRAM; turun lagi dengan ROM lebar, bagian 5)"],
    ["Siklus backbone 64x64 (2 frame, jeda 20%, tahanan 50%)", "84.366", "63.557 (-25%)"],
    ["Hasil", "bit-exact", "bit-exact"],
], [6.0, 5.5, 5.5], sorot=None))
s.append(Spacer(1, 4))
s.append(kotak("pipeline_100mhz/timing_sebelum_pipeline.rpt",
               kutip("pipeline_100mhz/timing_sebelum_pipeline.rpt", TIM, konteks_wns=True), "timing tanpa pipeline"))
s.append(kotak("pipeline_100mhz/timing_sesudah_pipeline.rpt",
               kutip("pipeline_100mhz/timing_sesudah_pipeline.rpt", TIM, konteks_wns=True), "timing dengan pipeline"))
s.append(kotak("pipeline_100mhz/modelsim_backbone64_sebelum.log",
               kutip("pipeline_100mhz/modelsim_backbone64_sebelum.log", [r"vsim -vopt"] + SIM[:3]),
               "simulasi tanpa pipeline"))
s.append(kotak("pipeline_100mhz/modelsim_backbone64_sesudah.log",
               kutip("pipeline_100mhz/modelsim_backbone64_sesudah.log", [r"vsim -vopt"] + SIM[:3]),
               "simulasi dengan pipeline"))
s.append(P("<b>Analisis dan keputusan.</b> Tanpa pipeline, jalur terpanjang (55 level logika) membuat clock maksimal "
           "sekitar 44 MHz. Pipeline menambah register, DSP, dan BRAM, tetapi LUT turun dan clock 100 MHz tercapai. "
           "Total siklus juga turun 25% karena masukan tidak lagi menunggu MAC selesai. "
           "Pipeline dipakai di jalur Q16.16 maupun INT8."))
s.append(PageBreak())

# ---- 5 ROM bobot ----------------------------------------------------------------
s.append(P("5. Perbandingan 3 - Penyimpanan bobot: ROM per bobot vs ROM ber-word lebar", "h1"))
s.append(P("<b>Metode A</b>: setiap bobot disimpan sebagai satu entri, lalu PAR_OC x PAR_IC x K x K entri dibaca "
           "sekaligus setiap siklus. Vivado harus menggandakan memori untuk memenuhi banyak port baca. "
           "<b>Metode B</b>: saat elaborasi, bobot disusun ulang menjadi satu word lebar per langkah komputasi, "
           "jadi cukup satu pembacaan per siklus. Untuk Q16.16, tabel sigmoid juga hanya disimpan separuh "
           "karena simetris (sudah dicek, 2049/2049 nilai)."))
s.append(tabel([
    ["Layer 0 (16x16, K26)", "ROM per bobot", "ROM ber-word lebar"],
    ["BRAM36", "32", "1"],
    ["DSP", "228", "228"],
    ["Simulasi netlist pasca-sintesis (xsim)", "bit-exact", "bit-exact"],
], [6.0, 5.5, 5.5], sorot=None))
s.append(Spacer(1, 4))
s.append(kotak("rom_bobot/util_l0_rom_lama.rpt", util_dedup("rom_bobot/util_l0_rom_lama.rpt"), "ROM per bobot"))
s.append(kotak("rom_bobot/util_l0_rom_lebar.rpt", util_dedup("rom_bobot/util_l0_rom_lebar.rpt"), "ROM lebar"))
s.append(kotak("rom_bobot/xsim_netlist_l0_rom_lebar.log", kutip("rom_bobot/xsim_netlist_l0_rom_lebar.log", SIM),
               "netlist ROM lebar"))
s.append(P("<b>Keputusan:</b> ROM ber-word lebar. Hasil hitungan identik, BRAM jauh lebih hemat. Dengan cara ini "
           "sintesis backbone 640 yang sebelumnya gagal kehabisan memori (RAM laptop) bisa selesai."))
s.append(PageBreak())

# ---- 6 simetris vs asimetris ------------------------------------------------------
s.append(P("6. Perbandingan 4 - Aktivasi INT8: simetris vs asimetris", "h1"))
s.append(P("<b>Metode A, simetris</b>: rentang aktivasi [-maks, +maks] dipetakan ke int8, zero point 0. "
           "<b>Metode B, asimetris</b>: rentang [min, maks] dipetakan ke int8 dengan zero point. Rentang sebelum SiLU "
           "juga dipotong di bawah -4, karena SiLU(-4) = -0,07 sudah hampir nol."))
s.append(P("6.1 Mencari sumber galat terlebih dulu", "h2"))
s.append(P("Dugaan awal: galat terbesar berasal dari skala bersama di blok C3k2. Dugaan ini diuji dan ternyata "
           "keliru. Skala terpisah untuk tiga tensor C3k2 hanya mengubah galat P3 dari 23,5% menjadi 23,2%, "
           "karena rentang ketiganya memang mirip. Uji fake-quant di PyTorch kemudian memisahkan galat bobot "
           "dan galat aktivasi:"))
s.append(kotak("backbone_int8/analisis_sumber_galat_int8.log", baca("backbone_int8/analisis_sumber_galat_int8.log"),
               "sumber galat (galat relatif per layer)"))
s.append(P("Galat bobot int8 kecil (P3 5,8%). Yang dominan adalah format aktivasi (P3 15,9%). Keluaran SiLU tidak "
           "pernah di bawah -0,28, jadi format simetris membuang hampir separuh kode int8. Format asimetris memotong "
           "galat menjadi separuh (8,0%). Per saluran lebih baik lagi (3,8%), tetapi butuh tabel SiLU per saluran "
           "(OUT_CH x 256 byte per layer) dan itu terlalu boros BRAM. Karena itu dipilih asimetris per tensor."))
s.append(P("6.2 Biaya hardware dan hasil", "h2"))
s.append(P("Perubahan RTL hanya dua: nilai padding di tepi gambar = zero point (bukan 0), dan residual C3k2 dikurangi "
           "zero point. Koreksi lainnya dilipat ke bias dan tabel LUT saat kalibrasi."))
s.append(tabel([
    ["", "Simetris", "Asimetris"],
    ["LUT (C3k2 layer 2, sintesis K26)", "15.769", "15.774 (+5)"],
    ["Galat P3, kalibrasi tetap p99,99 (rata-rata 99 gambar)", "26,1%", "14,3%"],
    ["Recall thd float", "93,2%", "94,5%"],
    ["Presisi thd float", "90,1%", "94,5%"],
    ["IoU rata-rata", "0,970", "0,983"],
    ["RTL vs model integer", "bit-exact", "bit-exact (ModelSim 8 uji + netlist C3k2)"],
], [7.0, 4.5, 5.5], sorot=None))
s.append(Spacer(1, 4))
s.append(kotak("backbone_int8/util_c3k2_int8_L2_16_netlist_asimetris.rpt",
               util_dedup("backbone_int8/util_c3k2_int8_L2_16_netlist_asimetris.rpt"), "LUT asimetris"))
s.append(kotak("backbone_int8/util_c3k2_int8_L2_16_netlist.rpt",
               util_dedup("backbone_int8/util_c3k2_int8_L2_16_netlist.rpt"), "LUT simetris"))
s.append(kotak("backbone_int8/kalibrasi_tetap_vs_per_gambar_p9999.log",
               kutip("backbone_int8/kalibrasi_tetap_vs_per_gambar_p9999.log",
                     [r"Gambar uji:", r"^  (tetap|per_gambar)", r"galat relatif"]), "simetris, 99 gambar"))
s.append(kotak("backbone_int8/kalibrasi_asimetris_tetap_vs_per_gambar_p9999.log",
               kutip("backbone_int8/kalibrasi_asimetris_tetap_vs_per_gambar_p9999.log",
                     [r"Gambar uji:", r"^  (tetap|per_gambar)", r"galat relatif"]), "asimetris, 99 gambar"))
s.append(kotak("backbone_int8/xsim_netlist_c3k2_int8_L2_16_asimetris.log",
               kutip("backbone_int8/xsim_netlist_c3k2_int8_L2_16_asimetris.log", SIM + [r"tb_int8 mode"]),
               "netlist C3k2 asimetris"))
s.append(PageBreak())

# ---- 7 kalibrasi -----------------------------------------------------------------
s.append(P("7. Perbandingan 5 - Kalibrasi skala: per gambar vs tetap", "h1"))
s.append(P("<b>Metode A, per gambar</b>: skala INT8 dihitung dari gambar yang sedang diproses. Ini tidak mungkin "
           "di FPGA, karena skala tertanam di bitstream (bobot, pengali requant, tabel LUT), jadi hanya dipakai "
           "sebagai batas atas. <b>Metode B, tetap</b>: rentang direkam dari 32 gambar kalibrasi (maksimum atau "
           "persentil antar gambar), lalu dipakai untuk semua gambar lain. Gambar kalibrasi dan gambar uji tidak "
           "tumpang tindih."))
s.append(tabel([
    ["Skema aktivasi", "Persentil", "Kalibrasi", "Recall", "Presisi thd float", "IoU"],
    ["Simetris", "maks", "tetap", "90,4%", "93,0%", "0,959"],
    ["Simetris", "maks", "per gambar", "89,7%", "94,7%", "0,971"],
    ["Simetris", "99,99", "tetap", "93,2%", "90,1%", "0,970"],
    ["Simetris", "99,99", "per gambar", "94,3%", "95,4%", "0,979"],
    ["Asimetris", "maks", "tetap", "93,2%", "91,7%", "0,975"],
    ["Asimetris", "99,99", "tetap", "94,5%", "94,5%", "0,983"],
    ["Asimetris", "99,99", "per gambar", "96,6%", "95,9%", "0,984"],
], [2.8, 2.2, 2.6, 2.4, 3.4, 3.6], sorot=[6]))
s.append(Spacer(1, 4))
s.append(kotak("backbone_int8/kalibrasi_asimetris_tetap_vs_per_gambar_max.log",
               kutip("backbone_int8/kalibrasi_asimetris_tetap_vs_per_gambar_max.log",
                     [r"Kalibrasi tetap:", r"Gambar uji:", r"^  (tetap|per_gambar)"]), "asimetris, persentil maks"))
s.append(P("<b>Analisis dan keputusan.</b> Kalibrasi tetap hanya sedikit di bawah batas atas per gambar "
           "(recall 94,5% vs 96,6%), jadi skala yang ditanam di bitstream cukup umum. Hasil awal 9/9 deteksi cocok "
           "pada 3 gambar contoh ternyata terlalu optimis. Pada 99 gambar, sekitar 5 dari 100 deteksi float tidak muncul atau bergeser. "
           "Dipakai: asimetris + kalibrasi tetap persentil 99,99."))
s.append(PageBreak())

# ---- 8 integrasi -----------------------------------------------------------------
s.append(P("8. Hasil integrasi saat ini dan cakupan verifikasi", "h1"))
s.append(P("Backbone L0-L5 INT8 dibungkus AXI-Stream: satu masukan (1 word per piksel RGB) dan dua keluaran "
           "(P3 dan layer 5, TLAST di akhir frame). Block design: Zynq UltraScale+ PS + 2 AXI DMA + backbone 640x640."))
s.append(tabel([
    ["Bitstream KV260 100 MHz", "WNS", "WHS", "LUT", "FF", "BRAM36", "DSP"],
    ["INT8 simetris (lama)", "+1,650 ns", "+0,010 ns", "88.885 (76%)", "68.813", "128,5 (89%)", "72"],
    ["INT8 asimetris (sekarang)", "+1,806 ns", "+0,010 ns", "89.040 (76%)", "68.828", "130 (90%)", "72 (6%)"],
], [4.2, 1.9, 1.9, 2.6, 1.8, 2.6, 2.0], sorot=[2]))
s.append(Spacer(1, 4))
s.append(kotak("backbone_int8/timing_bitstream_backbone_int8_asimetris_kv260.rpt",
               kutip("backbone_int8/timing_bitstream_backbone_int8_asimetris_kv260.rpt", TIM, konteks_wns=True),
               "timing bitstream"))
s.append(kotak("backbone_int8/util_bitstream_backbone_int8_asimetris_kv260.rpt",
               util_dedup("backbone_int8/util_bitstream_backbone_int8_asimetris_kv260.rpt"), "resource bitstream"))
s.append(P("Cakupan verifikasi", "h2"))
s.append(tabel([
    ["Tingkat", "Yang diuji", "Hasil"],
    ["RTL (ModelSim)", "Conv K3S2/K3S1/K1S1, conv layer 1 asli, C3k2 acak, C3k2 layer 2 dan 4 asli, "
                       "backbone L0-L5 64x64, pembungkus AXI-Stream (TLAST)", "Semua bit-exact, jeda 20%, tahanan 30-50%"],
    ["Netlist pasca-sintesis (xsim)", "Conv layer 0, C3k2 layer 2 (simetris dan asimetris)", "Bit-exact"],
    ["Netlist backbone penuh", "205.318 instance", "Tidak bisa: lisensi xsim gratis maks. 50.000 instance"],
    ["Board KV260", "Paket uji siap (bitstream, data, notebook)", "Belum, menunggu akses lab"],
], [3.8, 8.2, 5.0]))
s.append(Spacer(1, 4))
s.append(kotak("backbone_int8/modelsim_axis_backbone_int8_64.log",
               kutip("backbone_int8/modelsim_axis_backbone_int8_64.log", SIM + [r"TLAST", r"Input|Out"]),
               "pembungkus AXI-Stream backbone"))
s.append(kotak("backbone_int8/xsim_netlist_backbone_penuh_batas_lisensi.log",
               baca("backbone_int8/xsim_netlist_backbone_penuh_batas_lisensi.log"), "batas lisensi xsim"))
s.append(PageBreak())

# ---- 9 prioritas ------------------------------------------------------------------
s.append(P("9. Prioritas tim, keterbatasan, dan langkah berikutnya", "h1"))
s.append(P("9.1 Prioritas: presisi vs efisiensi", "h2"))
s += L([
    "<b>Pertama, muat di chip dan berjalan real-time (efisiensi).</b> Seluruh komputasi harus di FPGA pada "
    "100 MHz. Pilihan yang tidak muat (Q16.16 penuh) tidak dipakai, walaupun lebih presisi.",
    "<b>Kedua, presisi diukur dari hasil deteksi, bukan dari galat per layer.</b> Galat per layer INT8 bisa "
    "terlihat besar (12%) sementara deteksi akhirnya tetap sekitar 94,5% sama dengan float. Perbaikan presisi "
    "dipilih yang biayanya hampir nol (zero point: +5 LUT).",
    "<b>Ketiga, kebenaran hardware dijaga bit-exact.</b> Setiap perubahan diuji terhadap model integer Python, "
    "jadi hasil di board bisa diprediksi persis dari Python.",
    "Q16.16 dipertahankan sebagai acuan presisi (galat 0,03%) untuk memeriksa arsitektur.",
])
s.append(P("9.2 Keterbatasan penting: model penuh di KV260", "h2"))
s.append(P("Layer C2PSA (layer 10) memakai attention global: setiap posisi 20x20 terhubung ke semua posisi, jadi "
           "keluarannya baru bisa dihitung setelah seluruh frame masuk. Akibatnya keluaran layer 4 dan 6 harus "
           "disimpan satu frame penuh untuk sambungan skip ke neck."))
s.append(tabel([
    ["Masukan", "Bobot INT8", "Buffer skip L4 + L6 + L10", "Total", "Terhadap on-chip K26 (24,2 Mbit)"],
    ["640x640", "19,3 Mbit", "9,0 Mbit", "28,3 Mbit", "117% - tidak muat"],
    ["416x416", "19,3 Mbit", "3,8 Mbit", "23,1 Mbit", "95% - praktis tidak muat"],
    ["320x320", "19,3 Mbit", "2,3 Mbit", "21,6 Mbit", "89% - sangat sempit"],
], [2.4, 2.6, 4.2, 2.4, 5.4]))
s.append(Spacer(1, 4))
s.append(P("Angka di atas belum termasuk line buffer dan pemborosan BRAM. Backbone L0-L5 saja sudah memakai 90% BRAM. "
           "URAM pada UltraScale+ juga tidak bisa diberi nilai awal dari bitstream, sehingga bobot di URAM harus "
           "dimuat saat runtime. Kesimpulannya, model penuh butuh memori DDR (di sisi PS) untuk sebagian data, "
           "misalnya buffer skip atau bobot layer besar, dengan seluruh perhitungan tetap di FPGA. Arsitektur ini "
           "akan dibahas dengan tim."))
s.append(P("9.3 Langkah berikutnya", "h2"))
s += L([
    "Uji bitstream backbone INT8 di board KV260 (bit-exact dan kecepatan nyata).",
    "Rancangan memori untuk layer 6 ke atas (URAM + DDR), lalu C3k2 versi c3k, SPPF, C2PSA, neck, dan head dalam INT8.",
    "Mengurangi BRAM line buffer (lebar 1024 bit dengan kedalaman hanya 80-160 memboroskan BRAM).",
    "Bagian novelty (studi literatur dan posisi kontribusi) akan ditambahkan pada laporan berikutnya.",
])

# ---- lampiran ----------------------------------------------------------------------
s.append(PageBreak())
s.append(P("Lampiran - Daftar file bukti dan cara mengulang", "h1"))
s.append(P("Semua kotak bukti di laporan ini dikutip otomatis dari file berikut (folder <font face='Courier'>"
           "catatan/bukti/</font>):"))
rows = [["File", "Isi"]]
ket = {
    ".rpt": "Laporan Vivado (report_utilization / report_timing_summary)",
    ".log": "Log simulasi (ModelSim / xsim) atau log skrip evaluasi",
}
for d in sorted(os.listdir(BUKTI)):
    p = os.path.join(BUKTI, d)
    if os.path.isdir(p):
        for f in sorted(os.listdir(p)):
            rows.append([f"<font face='Courier' size='7'>{d}/{f}</font>", ket.get(os.path.splitext(f)[1], "")])
s.append(tabel(rows, [10.5, 6.5]))
s.append(Spacer(1, 8))
s.append(P("Perintah untuk mengulang (dari root repo):"))
s.append(kotak_cmd := Preformatted(
    "python scripts/int8/ekstrak_uji_int8.py --mode chain --yolo yolo26n.pt --image assets/gambar_tes.jpeg --size 64\n"
    "vsim -c -do sim/run_sim_int8.do                       # RTL INT8 vs golden (bit-exact)\n"
    "python scripts/int8/analisis_sumber_galat.py <folder coco128/images/train2017>\n"
    "python scripts/int8/uji_kalibrasi_int8.py --dir <folder coco128> --n-cal 32 --n-test 96 --pct 99.99\n"
    "python scripts/ekstrak_uji_backbone.py --mode chain --size 640 --yolo yolo26n.pt --image assets/gambar_tes.jpeg\n"
    "python catatan/laporan/buat_laporan_progress.py       # membuat ulang PDF ini", st["kode"]))

doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                        bottomMargin=1.8 * cm, title="Laporan progress - akselerator YOLO26n di FPGA",
                        author="Jose Luis Fernando Saragi", subject="Perbandingan pilihan desain", creator="")
doc.build(s, onFirstPage=kop, onLaterPages=kop)
print("Tersimpan:", OUT)
