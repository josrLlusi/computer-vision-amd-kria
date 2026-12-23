"""Membuat uji_murni_fpga.ipynb: gambar -> backbone (PL) -> mesin tahap 2 L6-22 (PL) -> head (PL) -> kotak deteksi.

Contoh: python kria/tahap2/buat_notebook_t2.py D:/kv_t2/board/uji_murni_fpga.ipynb
"""
import json
import sys

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}

cells = [
    md("""
# Uji YOLO26n @320 murni FPGA di KV260: gambar -> kotak deteksi

Bitstream `yolo_t2.bit` = tahap 1 (backbone + head) + mesin tahap 2 (layer 6-22 INT8). Alur satu frame:

| Tahap | Di mana | Isi |
|---|---|---|
| 1. Pra-proses | PS (numpy) | gambar letterbox 320x320 -> int8 |
| 2. Backbone L0-L5 INT8 | **FPGA** (`axi_dma_0`, `axi_dma_1`) | P3 40x40x128 dan layer 5 20x20x128 ke DDR |
| 3. Layer 6-22 INT8 | **FPGA** (mesin tahap 2, AXI-Lite `0xA102_0000`, data lewat HP1) | membaca P3/L5 langsung dari buffer DMA, menulis image masukan head ke DDR |
| 4. Salin image head | PS | DDR -> RAM aktivasi head (AXI-Lite) |
| 5. Head INT8 | **FPGA** (AXI-Lite `0xA000_0000`) | 24 conv, box decode, sigmoid, top-k 100 |
| 6. Pasca-proses | PS | ambang skor 0,25, koordinat letterbox -> gambar asli |

Semua perhitungan jaringan ada di PL dan semuanya integer, jadi setiap tahap harus **bit-exact** dengan model laptop.

Unggah ke **satu folder baru** (misalnya `yolo26_test/t2/`): `yolo_t2.bit`, `yolo_t2.hwh`, `neck_img.bin`,
`t2_data.npz`, `kelas.json`, folder `head/`, dan notebook ini.
"""),
    code("""
import json, time
from pathlib import Path
import numpy as np
from pynq import Overlay, Clocks, MMIO, allocate

ol = Overlay("yolo_t2.bit")
Clocks.fclk0_mhz = 100
print(f"clock PL {Clocks.fclk0_mhz:.1f} MHz, IP: {list(ol.ip_dict.keys())}")
dma0, dma1 = ol.axi_dma_0, ol.axi_dma_1

D = np.load("t2_data.npz")
KELAS = json.load(open("kelas.json"))
NAMA = [str(n) for n in D["nama"]]
print(f"{len(NAMA)} gambar uji, program mesin {int(D['n_inst'])} instruksi, memori aktivasi {int(D['puncak'])} word")
"""),
    md("## 1. Muat program head"),
    code("""
PROG, PAR, WGT, LUT, SIG, ACT, OUT = 0x100000, 0x200000, 0x300000, 0x400000, 0x500000, 0x600000, 0x700000
head = MMIO(0xA0000000, 0x800000)
ident, lanes = head.read(0x10), head.read(0x14) >> 16
print(f"ID head 0x{ident:08X} (harus 0x59323648), LANES {lanes}")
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

uji = D["head_words"][0]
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
        for i, w in enumerate(words):
            head.write(ACT + 4 * i, int(w))
"""),
    md("## 2. Siapkan mesin tahap 2 (program di DDR, alamat buffer)"),
    code("""
t2 = MMIO(0xA1020000, 0x10000)
IMG = np.fromfile("neck_img.bin", dtype=np.uint8)
progbuf = allocate(shape=(IMG.size,), dtype=np.uint8)
progbuf[:] = IMG
progbuf.flush()
inbuf = allocate(shape=(D["in_words"].shape[1],), dtype=np.uint32)
p3buf = allocate(shape=(D["p3_words"].shape[1],), dtype=np.uint32)
l5buf = allocate(shape=(D["l5_words"].shape[1],), dtype=np.uint32)
hbuf  = allocate(shape=(D["head_words"].shape[1],), dtype=np.uint32)

def alamat(off, a):
    t2.write(off, a & 0xFFFFFFFF)
    t2.write(off + 4, (a >> 32) & 0xFFFFFFFF)

alamat(0x08, progbuf.physical_address)   # IMG_BASE: program + bobot
alamat(0x10, p3buf.physical_address)     # REG0: keluaran layer 4 (P3) dari DMA backbone
alamat(0x18, l5buf.physical_address)     # REG1: keluaran layer 5 dari DMA backbone
alamat(0x20, hbuf.physical_address)      # REG2: image masukan head
for nm, off in (("IMG", 0x08), ("REG0", 0x10), ("REG1", 0x18), ("REG2", 0x20)):
    print(f"{nm:5s} 0x{t2.read(off + 4):08X}_{t2.read(off):08X}")
print(f"status mesin 0x{t2.read(0x04):X} (bit0 sibuk, bit1 selesai, bit2 galat AXI)")
"""),
    md("## 3. Fungsi satu frame"),
    code("""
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

def neck_pl(timeout=5.0):
    t2.write(0x00, 1)
    t = time.time()
    while not (t2.read(0x04) & 2):
        if time.time() - t > timeout:
            raise TimeoutError(f"mesin tahap 2 tidak selesai, PC {t2.read(0x3C)}")
    st = t2.read(0x04)
    assert not (st & 4), "galat AXI di mesin tahap 2"
    hbuf.invalidate()
    return {n: t2.read(o) for n, o in (("total", 0x28), ("conv", 0x2C), ("elt", 0x30), ("attn", 0x34), ("io", 0x38))}

def jalan_head(timeout=10.0):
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
    t = time.time(); backbone(words); T["backbone"] = time.time() - t
    t = time.time(); siklus = neck_pl(); T["neck_pl"] = time.time() - t
    t = time.time(); hw = np.array(hbuf); tulis_act(hw); T["salin_head"] = time.time() - t
    t = time.time(); rows, sh = jalan_head(); T["head"] = time.time() - t
    return dict(words=words, p3w=np.array(p3buf), l5w=np.array(l5buf), hw=hw, rows=rows,
                siklus=siklus, siklus_head=sh, T=T)
"""),
    md("## 4. Jalankan semua gambar uji dan bandingkan dengan laptop"),
    code("""
hasil = []
for k, nama in enumerate(NAMA):
    R = satu_frame(D["rgb"][k])
    hasil.append(R)
    R["ok"] = dict(pra=np.array_equal(R["words"], D["in_words"][k]),
                   backbone=np.array_equal(R["p3w"], D["p3_words"][k]) and np.array_equal(R["l5w"], D["l5_words"][k]),
                   neck=np.array_equal(R["hw"], D["head_words"][k]),
                   head=np.array_equal(R["rows"], D["rows"][k]))
    beda = int(np.count_nonzero(R["hw"].view(np.int8) != D["head_words"][k].view(np.int8)))
    T = R["T"]; total = sum(T.values()); s = R["siklus"]
    print(f"[{k+1}] {nama}")
    print("    bit-exact: " + ", ".join(f"{n} {v}" for n, v in R["ok"].items()) + f" | byte masukan head beda {beda}")
    print("    waktu: " + ", ".join(f"{n} {v*1000:.1f} ms" for n, v in T.items())
          + f" | total {total*1000:.0f} ms (~{1/total:.1f} fps)")
    print(f"    siklus mesin tahap 2: total {s['total']} ({s['total']/1e5:.2f} ms) = CONV {s['conv']} + ADD/MP {s['elt']}"
          f" + ATTN {s['attn']} + lain {s['io']} | inti head {R['siklus_head']/1e5:.2f} ms")
    for d in deteksi(R["rows"], D["lb"][k]):
        print(f"      {KELAS[int(d[5])]:<14} {d[4]:.2f}  [{d[0]:.0f}, {d[1]:.0f}, {d[2]:.0f}, {d[3]:.0f}]")

print("=" * 70)
for tahap in ("pra", "backbone", "neck", "head"):
    n = sum(R["ok"][tahap] for R in hasil)
    print(f"{tahap:9s}: {n}/{len(hasil)} gambar bit-exact")
rata = {n: np.mean([R['T'][n] for R in hasil]) * 1000 for n in hasil[0]['T']}
print("RATA-RATA WAKTU: " + ", ".join(f"{n} {v:.1f} ms" for n, v in rata.items())
      + f" | total {sum(rata.values()):.0f} ms per frame")
semua = all(all(R["ok"].values()) for R in hasil)
print("STATUS MURNI FPGA:", "LULUS (semua tahap bit-exact di semua gambar)" if semua else "GAGAL")
"""),
    md("## 5. Gambar kotak deteksi (disimpan sebagai PNG)"),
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
        im.save(f"hasil_t2_{Path(nama).stem}.png")
        display(im)
except ImportError as e:
    print("PIL tidak ada, lewati gambar:", e)
"""),
    md("## 6. (Opsional) Ulang 20 kali untuk waktu rata-rata"),
    code("""
ULANG = 20
t0 = time.time()
for i in range(ULANG):
    satu_frame(D["rgb"][i % len(NAMA)])
dt = (time.time() - t0) / ULANG
print(f"{ULANG} frame: rata-rata {dt*1000:.1f} ms per frame (~{1/dt:.1f} fps)")
"""),
    code("""
for b in (progbuf, inbuf, p3buf, l5buf, hbuf):
    b.freebuffer()
"""),
]

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = sys.argv[1] if len(sys.argv) > 1 else "uji_murni_fpga.ipynb"
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("notebook:", out)
