"""
uji_notebook_tiruan.py - Jalankan kode sel notebook uji_end_to_end.ipynb di laptop, dengan pynq ditiru:
DMA backbone diganti model integer backbone, MMIO head diganti model golden head (py/golden.py) yang
membaca RAM yang ditulis notebook. Memeriksa logika notebook (format word, kuantisasi, dekode) sebelum ke board.

Contoh: python kria/e2e/uji_notebook_tiruan.py D:/kv_e2e/board
"""
import json
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rantai as R  # noqa: E402

PAKET = sys.argv[1] if len(sys.argv) > 1 else "D:/kv_e2e/board"
os.chdir(PAKET)
sys.path.insert(0, PAKET)

bb = R.Backbone()
import golden as g  # noqa: E402


class Buf(np.ndarray):
    def freebuffer(self):
        pass


def allocate(shape, dtype):
    return np.zeros(shape, dtype).view(Buf)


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
        if self.peran == "p3":
            self.buf[:] = Kanal.out["p3"]
        elif self.peran == "l5":
            self.buf[:] = Kanal.out["l5"]


class DMA:
    def __init__(self, recv):
        self.sendchannel = Kanal("in")
        self.recvchannel = Kanal(recv)


class Overlay:
    def __init__(self, path):
        self.ip_dict = {"yolo_head": 0, "axi_dma_0": 0, "axi_dma_1": 0}
        self.axi_dma_0, self.axi_dma_1 = DMA("p3"), DMA("l5")


class MMIO:
    """Head tiruan: RAM per jendela (word 32 bit), start -> jalankan golden dengan program dari RAM."""

    def __init__(self, base, size):
        self.mem = {}
        self.array = _Arr(self)
        self.rows = np.zeros((0, 6), np.int64)
        meta = json.load(open(os.path.join("head", "meta.json")))
        self.meta = meta

    def write(self, off, v):
        self.mem[off] = int(v) & 0xFFFFFFFF
        if off == 0:
            self._jalan()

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
            i = (off - 0x700000) // 4
            return int(self.rows.reshape(-1)[i]) & 0xFFFFFFFF
        return self.mem.get(off, 0)

    def _jalan(self):
        # program head dari paket (sama dengan yang ditulis notebook), masukan ACT dari RAM tiruan
        P = HEAD.P
        n = P.n_input_words
        w = np.array([self.mem.get(0x600000 + 4 * i, 0) for i in range(n * 4)], dtype=np.uint32)
        act = P.act_init.copy()
        act[:n] = w.view(np.int8).reshape(n, 16)
        a, b = g.golden_layers(P, act)
        self.rows = np.array(g.post(a, b, P, 100), dtype=np.int64)


class _Arr:
    def __init__(self, m):
        self.m = m

    def __setitem__(self, sl, v):
        for k, x in zip(range(sl.start, sl.stop), np.asarray(v)):
            self.m.mem[4 * k] = int(x)


pynq = types.ModuleType("pynq")
pynq.Overlay, pynq.MMIO, pynq.allocate = Overlay, MMIO, allocate
pynq.Clocks = types.SimpleNamespace(fclk0_mhz=100)
sys.modules["pynq"] = pynq

# Program head yang sama dengan paket: dibangun ulang dari hex paket
D0 = np.load("e2e_data.npz")
HEAD = types.SimpleNamespace()
if str(D0["kal"]) == "tim":
    HEAD.P = R.Head().P
else:
    import pickle
    HEAD.P = R.Head(pickle.load(open(os.path.join(HERE, "data", "kal_head_feats.pkl"), "rb")),
                    float(json.load(open("head/kalibrasi.json"))["pct"])).P
d = __import__("tempfile").mkdtemp()
g.write_files(HEAD.P, d)
for f in ("prog.hex", "wgt.hex", "par.hex", "lut.hex", "sig.hex"):
    assert open(f"{d}/{f}").read() == open(f"head/{f}").read(), f"program head tiruan beda: {f}"

nb = json.load(open("uji_end_to_end.ipynb", encoding="utf-8"))
ns = {"__name__": "__main__"}
for c in nb["cells"]:
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    src = src.replace(" if p.exists()), None)", "), None)")
    if "PIL" in src and "ImageDraw" in src:
        src = src.replace("display(im)", "pass")
    exec(compile(src, "<sel>", "exec"), ns)
print("Semua sel notebook jalan di tiruan.")
