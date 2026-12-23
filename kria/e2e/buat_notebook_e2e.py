"""Membuat uji_end_to_end.ipynb: gambar -> backbone FPGA -> layer 6-22 di PS -> head FPGA -> kotak deteksi.

Contoh: python kria/e2e/buat_notebook_e2e.py D:/kv_e2e/board/uji_end_to_end.ipynb
"""
import json
import sys

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}

cells = [
    md("""
# Uji end-to-end YOLO26n @320 di KV260: gambar -> kotak deteksi

Bitstream yang dipakai sama dengan tahap 1 (`yolo_gab.bit`, sudah lulus). Alur satu frame:

| Tahap | Di mana | Isi |
|---|---|---|
| 1. Pra-proses | PS (numpy) | gambar letterbox 320x320 -> int8 (skala 1/127) |
| 2. Backbone L0-L5 INT8 | **FPGA** (`axi_dma_0`, `axi_dma_1`) | keluaran P3 40x40x128 dan layer 5 20x20x128 |
| 3. Layer 6-22 (sisa backbone + neck) | PS (numpy float32, `neck_np.py`) | keluaran P3/P4/P5 untuk head |
| 4. Head INT8 | **FPGA** (AXI-Lite @ `0xA000_0000`) | 24 conv, box decode, sigmoid, top-k 100 |
| 5. Pasca-proses | PS | ambang skor 0,25, koordinat letterbox -> gambar asli |

Unggah ke **satu folder baru** (misalnya `yolo26_test/e2e/`): semua isi paket (`neck_np.py`, `neck_w.npz`,
`e2e_data.npz`, `kelas.json`, folder `head/`) dan notebook ini. Bitstream diambil dari `../gabungan/`
(folder uji tahap 1); bila tidak ada, salin `yolo_gab.bit` dan `yolo_gab.hwh` ke folder ini.

Pemeriksaan tiap tahap terhadap model laptop: backbone harus **bit-exact**; masukan head boleh beda +-1 di
sedikit elemen (neck float, urutan penjumlahan ARM vs x86 berbeda); deteksi akhir dibandingkan per baris.
"""),
    code("""
import json, time
from pathlib import Path
import numpy as np
from pynq import Overlay, Clocks, MMIO, allocate
import neck_np

BIT = next((p for p in (Path("yolo_gab.bit"), Path("../gabungan/yolo_gab.bit")) if p.exists()), None)
assert BIT, "yolo_gab.bit tidak ada: salin yolo_gab.bit dan yolo_gab.hwh (tahap 1) ke folder ini"
ol = Overlay(str(BIT))
Clocks.fclk0_mhz = 100
print(f"bitstream {BIT}, clock PL {Clocks.fclk0_mhz:.1f} MHz, IP: {list(ol.ip_dict.keys())}")
dma0, dma1 = ol.axi_dma_0, ol.axi_dma_1

D = np.load("e2e_data.npz")
KELAS = json.load(open("kelas.json"))
NAMA = [str(n) for n in D["nama"]]
S_P3, Z_P3, S_L5, Z_L5 = float(D["s_p3"]), int(D["z_p3"]), float(D["s_l5"]), int(D["z_l5"])
S_IN = [float(s) for s in D["s_in"]]
NET = neck_np.muat("neck_w.npz")
print(f"{len(NAMA)} gambar uji, kalibrasi head: {D['kal']}, skala masukan head {np.round(S_IN, 5)}")
"""),
    md("## 1. Muat program head"),
    code("""
PROG, PAR, WGT, LUT, SIG, ACT, OUT = 0x100000, 0x200000, 0x300000, 0x400000, 0x500000, 0x600000, 0x700000
head = MMIO(0xA0000000, 0x800000)
ident, lanes = head.read(0x10), head.read(0x14) >> 16
print(f"ID 0x{ident:08X} (harus 0x59323648), LANES {lanes}")
assert ident == 0x59323648 and lanes == 16

def baca_hex(nama):
    return [int(l, 16) for l in Path("head", nama).read_text().split() if l.strip()]

def tulis_lebar(base, words, nch):
    for i, w in enumerate(words):
        for c in range(nch):
            head.write(base + (i * nch + c) * 4, (w >> (32 * c)) & 0xFFFFFFFF)

t0 = time.time()
tulis_lebar(PROG, baca_hex("prog.hex"), 1)
tulis_lebar(PAR,  baca_hex("par.hex"), 2)
tulis_lebar(WGT,  baca_hex("wgt.hex"), lanes // 4)
tulis_lebar(LUT,  baca_hex("lut.hex"), 1)
tulis_lebar(SIG,  baca_hex("sig.hex"), 1)
print(f"program + bobot head dimuat dalam {time.time() - t0:.1f} s")

# Tulis RAM aktivasi: coba jalur cepat (MMIO.array), periksa dengan baca-balik; bila beda, pakai per word.
def tulis_act_lambat(words):
    for i, w in enumerate(words):
        head.write(ACT + 4 * i, int(w))

uji = D["act_words"][0]
CEPAT = False
try:
    head.array[ACT // 4: ACT // 4 + len(uji)] = uji
    balik = np.array([head.read(ACT + 4 * i) for i in range(len(uji))], dtype=np.uint32)
    CEPAT = bool(np.array_equal(balik, uji))
except Exception as e:
    print("jalur cepat gagal:", e)
print("tulis ACT:", "cepat (MMIO.array, terverifikasi baca-balik)" if CEPAT else "per word (head.write)")

def tulis_act(words):
    if CEPAT:
        head.array[ACT // 4: ACT // 4 + len(words)] = words
    else:
        tulis_act_lambat(words)
"""),
    md("## 2. Fungsi satu frame"),
    code("""
NB = D["in_words"].shape[1]
inbuf = allocate(shape=(NB,), dtype=np.uint32)
p3buf = allocate(shape=(D["p3_words"].shape[1],), dtype=np.uint32)
l5buf = allocate(shape=(D["l5_words"].shape[1],), dtype=np.uint32)

def pra_proses(rgb):
    x = np.asarray(rgb, dtype=np.float64) / 255.0
    q = np.clip(np.round(x / (1.0 / 127)), -127, 127).astype(np.int8).astype(np.uint8).astype(np.uint32)
    return (q[..., 0] | (q[..., 1] << 8) | (q[..., 2] << 16)).reshape(-1)

def backbone(words):
    inbuf[:] = words
    dma1.recvchannel.transfer(l5buf)
    dma0.recvchannel.transfer(p3buf)
    dma0.sendchannel.transfer(inbuf)
    dma0.sendchannel.wait(); dma0.recvchannel.wait(); dma1.recvchannel.wait()
    return np.array(p3buf), np.array(l5buf)

def dari_words(w, C, H, W):
    return w.view(np.int8).reshape(H, W, C).transpose(2, 0, 1)

def ke_act(feats):
    # P3/P4/P5 float -> int8 skala head -> word RAM aktivasi (HWC, 16 saluran per word 128 bit)
    blok = []
    for f, s in zip(feats, S_IN):
        q = np.clip(np.round(f / s), -128, 127).astype(np.int8)
        blok.append(np.ascontiguousarray(q.transpose(1, 2, 0)).reshape(-1))
    return np.concatenate(blok).view(np.uint32)

def jalan_head(act_words, timeout=10.0):
    tulis_act(act_words)
    head.write(0x00, 1)
    t = time.time()
    while not (head.read(0x04) & 2):
        if time.time() - t > timeout:
            raise TimeoutError("head tidak selesai")
    n = head.read(0x08)
    rows = np.zeros((n, 6), dtype=np.int64)
    for i in range(n):
        for f in range(6):
            v = head.read(OUT + (i * 6 + f) * 4)
            rows[i, f] = (v - (1 << 32) if v & 0x80000000 else v) if f < 4 else (v & 0xFFFF)
    return rows, head.read(0x0C)

def deteksi(rows, lb, conf=0.25):
    r, left, top, h, w = lb
    a = rows.astype(np.float64).copy()
    a[:, :4] /= 4.0; a[:, 4] /= 65535.0
    a = a[a[:, 4] > conf]
    a[:, [0, 2]] = np.clip((a[:, [0, 2]] - left) / r, 0, w)
    a[:, [1, 3]] = np.clip((a[:, [1, 3]] - top) / r, 0, h)
    return a

def satu_frame(rgb):
    T = {}
    t = time.time(); words = pra_proses(rgb); T["pra"] = time.time() - t
    t = time.time(); p3w, l5w = backbone(words); T["backbone"] = time.time() - t
    t = time.time()
    l4 = ((dari_words(p3w, 128, 40, 40).astype(np.int64) - Z_P3) * S_P3).astype(np.float32)
    l5 = ((dari_words(l5w, 128, 20, 20).astype(np.int64) - Z_L5) * S_L5).astype(np.float32)
    feats = neck_np.jalankan(NET, l4, l5)
    T["neck_ps"] = time.time() - t
    t = time.time(); act = ke_act(feats); T["kuant"] = time.time() - t
    t = time.time(); rows, siklus = jalan_head(act); T["head"] = time.time() - t
    return dict(words=words, p3w=p3w, l5w=l5w, act=act, rows=rows, siklus=siklus, T=T)
"""),
    md("## 3. Jalankan semua gambar uji dan bandingkan dengan laptop"),
    code("""
def kunci_deteksi(rows):
    # himpunan deteksi di atas ambang, tanpa peduli urutan (skor kembar boleh bertukar posisi)
    return sorted(tuple(r) for r in rows.tolist() if r[4] / 65535 > 0.25)

hasil = []
for k, nama in enumerate(NAMA):
    R = satu_frame(D["rgb"][k])
    hasil.append(R)
    ok_in = np.array_equal(R["words"], D["in_words"][k])
    ok_bb = np.array_equal(R["p3w"], D["p3_words"][k]) and np.array_equal(R["l5w"], D["l5_words"][k])
    a_b, a_l = R["act"].view(np.int8).astype(int), D["act_words"][k].view(np.int8).astype(int)
    beda_act = int(np.count_nonzero(a_b != a_l)); maks_act = int(np.abs(a_b - a_l).max())
    sama_rows = int(sum(np.array_equal(x, y) for x, y in zip(R["rows"], D["rows"][k])))
    R["det_sama"] = kunci_deteksi(R["rows"]) == kunci_deteksi(D["rows"][k])
    T = R["T"]; total = sum(T.values())
    print(f"[{k+1}] {nama}")
    print(f"    pra-proses sama: {ok_in} | backbone bit-exact: {ok_bb} | masukan head beda {beda_act}/{a_b.size} "
          f"(maks {maks_act}) | baris head sama {sama_rows}/{len(D['rows'][k])} | deteksi sama: {R['det_sama']}")
    print("    waktu: " + ", ".join(f"{n} {v*1000:.1f} ms" for n, v in T.items())
          + f" | total {total*1000:.0f} ms (~{1/total:.1f} fps), inti head {R['siklus']/100e3:.2f} ms")
    for d in deteksi(R["rows"], D["lb"][k]):
        print(f"      {KELAS[int(d[5])]:<14} {d[4]:.2f}  [{d[0]:.0f}, {d[1]:.0f}, {d[2]:.0f}, {d[3]:.0f}]")

semua_bb = all(np.array_equal(R["p3w"], D["p3_words"][k]) and np.array_equal(R["l5w"], D["l5_words"][k])
               for k, R in enumerate(hasil))
sama = sum(sum(np.array_equal(x, y) for x, y in zip(R["rows"], D["rows"][k])) for k, R in enumerate(hasil))
tot = sum(len(D["rows"][k]) for k in range(len(NAMA)))
print("=" * 70)
print(f"BACKBONE: {'LULUS (bit-exact semua gambar)' if semua_bb else 'GAGAL'}")
print(f"BARIS HEAD vs laptop: {sama}/{tot} sama persis; deteksi (skor > 0,25) sama di "
      f"{sum(R['det_sama'] for R in hasil)}/{len(hasil)} gambar")
rata = {n: np.mean([R['T'][n] for R in hasil]) * 1000 for n in hasil[0]['T']}
print("RATA-RATA WAKTU: " + ", ".join(f"{n} {v:.1f} ms" for n, v in rata.items())
      + f" | total {sum(rata.values()):.0f} ms per frame")
print("STATUS END-TO-END:", "LULUS" if semua_bb and sama == tot else ("LULUS (beda kecil dari neck float, lihat atas)" if semua_bb else "GAGAL"))
"""),
    md("## 4. Gambar kotak deteksi (disimpan sebagai PNG)"),
    code("""
try:
    from PIL import Image, ImageDraw
    from IPython.display import display
    for k, nama in enumerate(NAMA):
        im = Image.fromarray(D["rgb"][k])
        dr = ImageDraw.Draw(im)
        for x1, y1, x2, y2, s, c in hasil[k]["rows"].astype(float):
            if s / 65535 > 0.25:
                dr.rectangle([x1 / 4, y1 / 4, x2 / 4, y2 / 4], outline=(255, 0, 0), width=2)
                dr.text((x1 / 4 + 2, y1 / 4 + 1), f"{KELAS[int(c)]} {s/65535:.2f}", fill=(255, 255, 0))
        im.save(f"hasil_{Path(nama).stem}.png")
        display(im)
except ImportError as e:
    print("PIL tidak ada, lewati gambar:", e)
"""),
    md("""
## 5. (Opsional) Gambar sendiri

Ganti `GAMBAR` dengan file JPG/PNG di folder ini. Letterbox di sini memakai PIL (bukan OpenCV seperti di laptop),
jadi hanya untuk dicoba, tidak dibandingkan dengan golden.
"""),
    code("""
GAMBAR = None   # contoh: "foto.jpg"
if GAMBAR:
    from PIL import Image
    im = Image.open(GAMBAR).convert("RGB")
    w, h = im.size
    r = min(320 / h, 320 / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    left, top = int(round((320 - nw) / 2 - 0.1)), int(round((320 - nh) / 2 - 0.1))
    kanvas = Image.new("RGB", (320, 320), (114, 114, 114))
    kanvas.paste(im.resize((nw, nh), Image.BILINEAR), (left, top))
    R = satu_frame(np.asarray(kanvas))
    for d in deteksi(R["rows"], (r, left, top, h, w)):
        print(f"{KELAS[int(d[5])]:<14} {d[4]:.2f}  [{d[0]:.0f}, {d[1]:.0f}, {d[2]:.0f}, {d[3]:.0f}]")
    print({n: f"{v*1000:.1f} ms" for n, v in R["T"].items()})
"""),
    code("""
inbuf.freebuffer(); p3buf.freebuffer(); l5buf.freebuffer()
"""),
]

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
with open(sys.argv[1] if len(sys.argv) > 1 else "uji_end_to_end.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("notebook:", sys.argv[1] if len(sys.argv) > 1 else "uji_end_to_end.ipynb")
