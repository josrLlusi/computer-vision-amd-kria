"""
uji_notebook_t2_tiruan.py - Jalankan sel uji_murni_fpga.ipynb di laptop dengan pynq ditiru:
  DMA backbone   -> model integer backbone
  mesin tahap 2  -> eksekutor acuan prog_neck (membaca program dan buffer lewat alamat fisik tiruan)
  head           -> golden head tim (py/golden.py) yang membaca RAM yang ditulis notebook
Memeriksa logika notebook (alamat register, format buffer, salin image head) sebelum ke board.

Contoh: python kria/tahap2/uji_notebook_t2_tiruan.py D:/kv_t2/board
"""
import json
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "e2e"))
import rantai as R  # noqa: E402
import prog_neck as PN  # noqa: E402

PAKET = sys.argv[1] if len(sys.argv) > 1 else "D:/kv_t2/board"
os.chdir(PAKET)
bb = R.Backbone()
import golden as g  # noqa: E402

FISIK = {}                       # alamat fisik tiruan -> buffer
_berikut = [0x4000_0000]


class Buf(np.ndarray):
    def freebuffer(self):
        pass

    def flush(self):
        pass

    def invalidate(self):
        pass


def allocate(shape, dtype):
    b = np.zeros(shape, dtype).view(Buf)
    b.physical_address = _berikut[0]
    FISIK[b.physical_address] = b
    _berikut[0] += (b.nbytes + 0xFFFF) // 0x10000 * 0x10000
    return b


class Kanal:
    def __init__(self, peran):
        self.peran = peran

    def transfer(self, buf):
        if self.peran == "in":
            x = np.asarray(buf).astype(np.uint32)
            q = np.stack([(x >> (8 * c)) & 0xFF for c in range(3)], -1).astype(np.uint8).view(np.int8)
            q = q.reshape(320, 320, 3).transpose(2, 0, 1).astype(np.int64)
            p3, l5 = bb.jalan(q)
            Kanal.out = dict(p3=R.to_words(p3), l5=R.to_words(l5))
        else:
            self.buf = buf

    def wait(self):
        if self.peran in ("p3", "l5"):
            self.buf[:] = Kanal.out[self.peran]


class DMA:
    def __init__(self, recv):
        self.sendchannel = Kanal("in")
        self.recvchannel = Kanal(recv)


class Overlay:
    def __init__(self, path):
        assert os.path.basename(path) == "yolo_t2.bit"
        self.ip_dict = {"yolo_head": 0, "yolo_t2": 0, "axi_dma_0": 0, "axi_dma_1": 0}
        self.axi_dma_0, self.axi_dma_1 = DMA("p3"), DMA("l5")


class MesinT2:
    """Register AXI-Lite mesin tahap 2; start -> eksekutor acuan pada buffer yang ditunjuk register."""

    def __init__(self):
        self.reg = {}
        self.st = 0

    def write(self, off, v):
        self.reg[off] = int(v) & 0xFFFFFFFF
        if off == 0 and v & 1:
            a = lambda o: self.reg.get(o, 0) | (self.reg.get(o + 4, 0) << 32)
            img = bytes(FISIK[a(0x08)])
            ddr = {PN.REG_L4: bytearray(FISIK[a(0x10)].tobytes()), PN.REG_L5: bytearray(FISIK[a(0x18)].tobytes()),
                   PN.REG_HEAD: bytearray(FISIK[a(0x20)].nbytes)}
            PN.eksekusi(img, ddr, int(D0["puncak"]))
            FISIK[a(0x20)][:] = np.frombuffer(bytes(ddr[PN.REG_HEAD]), dtype=np.uint32)
            self.st = 2

    def read(self, off):
        if off in (0x00, 0x04):
            return self.st
        if 0x28 <= off <= 0x3C:
            return 0
        return self.reg.get(off, 0)


class Head:
    def __init__(self):
        self.mem = {}
        self.array = _Arr(self)
        self.rows = np.zeros((0, 6), np.int64)

    def write(self, off, v):
        self.mem[off] = int(v) & 0xFFFFFFFF
        if off == 0:
            P = HEAD_P
            n = P.n_input_words
            w = np.array([self.mem.get(0x600000 + 4 * i, 0) for i in range(n * 4)], dtype=np.uint32)
            act = P.act_init.copy()
            act[:n] = w.view(np.int8).reshape(n, 16)
            a, b = g.golden_layers(P, act)
            self.rows = np.array(g.post(a, b, P, 100), dtype=np.int64)

    def read(self, off):
        if off == 0x10:
            return 0x59323648
        if off == 0x14:
            return 16 << 16
        if off == 0x04:
            return 2
        if off == 0x08:
            return len(self.rows)
        if off == 0x0C:
            return 0
        if off >= 0x700000:
            return int(self.rows.reshape(-1)[(off - 0x700000) // 4]) & 0xFFFFFFFF
        return self.mem.get(off, 0)


class _Arr:
    def __init__(self, m):
        self.m = m

    def __setitem__(self, sl, v):
        for k, x in zip(range(sl.start, sl.stop), np.asarray(v)):
            self.m.mem[4 * k] = int(x)


def MMIO(base, size):
    return {0xA0000000: Head, 0xA1020000: MesinT2}[base]()


pynq = types.ModuleType("pynq")
pynq.Overlay, pynq.MMIO, pynq.allocate = Overlay, MMIO, allocate
pynq.Clocks = types.SimpleNamespace(fclk0_mhz=100)
sys.modules["pynq"] = pynq

D0 = np.load("t2_data.npz")
HEAD_P = R.Head().P
d = __import__("tempfile").mkdtemp()
g.write_files(HEAD_P, d)
for f in ("prog.hex", "wgt.hex", "par.hex", "lut.hex", "sig.hex"):
    assert open(f"{d}/{f}").read() == open(f"head/{f}").read(), f"program head tiruan beda: {f}"

nb = json.load(open("uji_murni_fpga.ipynb", encoding="utf-8"))
ns = {"__name__": "__main__"}
for c in nb["cells"]:
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    if "PIL" in src and "ImageDraw" in src:
        src = src.replace("display(im)", "pass")
    if "ULANG = 20" in src:
        src = src.replace("ULANG = 20", "ULANG = 1")
    exec(compile(src, "<sel>", "exec"), ns)
print("Semua sel notebook jalan di tiruan.")
