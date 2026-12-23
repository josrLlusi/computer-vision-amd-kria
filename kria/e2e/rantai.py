"""
rantai.py - Model rantai end-to-end YOLO26n @320 untuk laptop (acuan board):

  gambar -> letterbox 320 -> [backbone L0-L5 INT8, bit-exact dengan bitstream]
         -> P3/L5 int8 -> float -> [layer 6-22 numpy float32, neck_np.py, = PS di board]
         -> P3/P4/P5 float -> int8 skala head -> [head INT8 tim, py/golden.py, bit-exact dengan RTL]
         -> 100 baris (x1 y1 x2 y2 seperempat piksel letterbox, skor u16, kelas)

Dipakai oleh siapkan_e2e.py (paket board + golden) dan uji_e2e.py (akurasi vs float).
"""
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (HERE, os.path.join(ROOT, "scripts", "int8"), os.path.join(ROOT, "py")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("YOLO_OFFLINE", "true")
import ekstrak_uji_int8 as E  # noqa: E402
import neck_np  # noqa: E402

N = 320
KAL_BB = "D:/kv_data/kalibrasi_asim_640_p99.99.npy"     # kalibrasi yang tertanam di bitstream tahap 1
PT = os.path.join(ROOT, "yolo26n.pt")


# --------------------------------------------------------------------------- pra-proses
def letterbox(bgr, n=N):
    """Sama dengan ultralytics LetterBox(auto=False) / UltraHead.letterbox: RGB uint8 n x n, r, kiri, atas."""
    import cv2
    h, w = bgr.shape[:2]
    r = min(n / h, n / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (n - nw) / 2, (n - nh) / 2
    img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else bgr
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return img[..., ::-1].copy(), r, left, top


def input_q(rgb):
    """RGB uint8 HxWx3 -> int8 CHW, skala 1/127 (sama dengan chain_build)."""
    x = np.asarray(rgb, dtype=np.float64).transpose(2, 0, 1) / 255.0
    return np.clip(np.round(x / (1.0 / 127)), -127, 127).astype(np.int64)


def input_words(rgb):
    """Format DMA backbone: 1 word per piksel, R | G<<8 | B<<16 (int8)."""
    x = input_q(rgb).transpose(1, 2, 0).astype(np.int8).astype(np.uint8).astype(np.uint32)
    return (x[..., 0] | (x[..., 1] << 8) | (x[..., 2] << 16)).reshape(-1)


def to_words(a):
    """int8 CHW -> uint32 HWC, 4 saluran per word (format keluaran DMA backbone)."""
    b = np.ascontiguousarray(np.asarray(a).transpose(1, 2, 0).astype(np.int8))
    return b.reshape(-1).view(np.uint32).copy()


def from_words(w, C, H, W):
    """Kebalikan to_words."""
    return np.asarray(w, dtype=np.uint32).view(np.int8).reshape(H, W, C).transpose(2, 0, 1).astype(np.int64)


# --------------------------------------------------------------------------- backbone INT8
class Backbone:
    """Parameter INT8 backbone dari kalibrasi bitstream; jalan() = model integer bit-exact RTL."""

    def __init__(self, kal=KAL_BB, n=N):
        E.pakai_kalibrasi(np.load(kal).tolist())
        try:
            r = E.chain_build(PT, os.path.join(ROOT, "assets", "gambar_tes.jpeg"), n)
        finally:
            E.pakai_kalibrasi(None)
        self.P = r["files"]
        _, self.s3, _, self.z3 = r["p3"]
        _, self.s5, _, self.z5 = r["l5"]

    def _c3k2(self, xq, i):
        P = {k: self.P[f"L{i}i8.{k}."] for k in ("cv1", "m0.cv1", "m0.cv2", "cv2")}
        a = E.run(xq, P["cv1"])
        C = a.shape[0] // 2
        z_a = P["cv1"]["zo"]
        t = E.run(a[C:], P["m0.cv1"])
        u = E.run(t, P["m0.cv2"])
        z = np.clip(a[C:] + u - z_a, -128, 127)
        return E.run(np.concatenate([a, z]), P["cv2"])

    def jalan(self, xq):
        x = xq
        for i in range(6):
            x = self._c3k2(x, i) if i in (2, 4) else E.run(x, self.P[f"L{i}i8."])
            if i == 4:
                p3 = x
        return p3, x

    def dequant(self, p3, l5):
        return ((p3 - self.z3) * self.s3).astype(np.float32), ((l5 - self.z5) * self.s5).astype(np.float32)


# --------------------------------------------------------------------------- head INT8 (tim)
def kalibrasi_persentil(q, head, feats_list, pct):
    """Seperti quantize.calibrate milik tim, tetapi SEMUA rentang (masukan, pra/pasca aktivasi tiap layer,
    logit kelas) memakai persentil |x| gabungan semua gambar kalibrasi, bukan maksimum. Format keluaran sama,
    jadi program head (RTL) tidak berubah; hanya angka skala/bias/multiplier."""
    acc = dict(s_in=[[] for _ in range(3)], box=[None] * 3, cls=[None] * 3, cls_last=[])
    for feats in feats_list:
        for s in range(3):
            acc["s_in"][s].append(np.abs(feats[s]).ravel())
            for kind in ("box", "cls"):
                outs = q.fchain(head[kind][s], feats[s])
                cur = [(np.abs(pre).ravel(), np.abs(post).ravel()) for pre, post in outs]
                if acc[kind][s] is None:
                    acc[kind][s] = [([a], [b]) for a, b in cur]
                else:
                    for (la, lb), (a, b) in zip(acc[kind][s], cur):
                        la.append(a)
                        lb.append(b)
                if kind == "cls":
                    acc["cls_last"].append(cur[-1][1])
    P = lambda arrs: float(np.percentile(np.concatenate(arrs), pct))
    st = dict(s_in=[max(P(acc["s_in"][s]) / 127.0, 1e-9) for s in range(3)],
              box=[[(P(a), P(b)) for a, b in acc["box"][s]] for s in range(3)],
              cls=[[(P(a), P(b)) for a, b in acc["cls"][s]] for s in range(3)])
    st["cls_max"] = P(acc["cls_last"])
    st["s_cls"] = max(st["cls_max"] / 127.0, 1e-9)
    return st


class Head:
    """Program head tim. kal=None: paket asli tim (kalibrasi gambar_tes, = golden/320).
    kal=list fitur [[p3,p4,p5], ...]: kalibrasi ulang dengan fitur dari rantai kita."""

    def __init__(self, kal=None, pct=100.0):
        import quantize as q
        from ultra_adapter import UltraHead
        import cv2
        self.q = q
        u = UltraHead(PT)
        self.head, self.nc, self.names = u.head, u.nc, u.names
        bgr = cv2.imread(os.path.join(ROOT, "assets", "gambar_tes.jpeg"))
        feats0, _ = u.features(bgr, N)
        if kal is None:
            self.P, info = q.quantize_head(u.head, feats0, u.nc, FB=5, lanes=16)
            self.st = info["st"]
        else:
            self.st = q.calibrate(u.head, kal, pct) if pct >= 100 else kalibrasi_persentil(q, u.head, kal, pct)
            self.P = q.build_program(u.head, self.st, feats0, u.nc, FB=5, lanes=16)
        self.s_in = list(self.st["s_in"])

    def quant(self, feats):
        return [self.q.quantize_input(f, self.s_in[s]) for s, f in enumerate(feats)]

    def act_words(self, fq):
        """Isi RAM aktivasi masukan (word 128 bit sebagai 4 x uint32, byte rendah = saluran rendah)."""
        import golden as g
        act = g.set_inputs(self.P, fq)[:self.P.n_input_words]            # (n_words, 16) int
        return act.astype(np.int8).reshape(-1).view(np.uint32).copy()

    def jalan(self, fq, K=100):
        import golden as g
        act, box = g.golden_layers(self.P, g.set_inputs(self.P, fq))
        return np.array(g.post(act, box, self.P, K), dtype=np.int64)


def baris_ke_deteksi(rows, r, left, top, shape, conf=0.25):
    """Baris head -> [x1 y1 x2 y2 skor kelas] di piksel gambar asli (skor > conf)."""
    a = np.asarray(rows, dtype=np.float64).reshape(-1, 6).copy()
    a[:, :4] /= 4.0
    a[:, 4] /= 65535.0
    a = a[a[:, 4] > conf]
    h, w = shape
    a[:, [0, 2]] = np.clip((a[:, [0, 2]] - left) / r, 0, w)
    a[:, [1, 3]] = np.clip((a[:, [1, 3]] - top) / r, 0, h)
    return a


class Rantai:
    def __init__(self, head_kal=None):
        self.bb = Backbone()
        self.neck = neck_np.muat(os.path.join(HERE, "data", "neck_w.npz"))
        self.hd = Head(head_kal)

    def fitur(self, rgb):
        p3q, l5q = self.bb.jalan(input_q(rgb))
        l4f, l5f = self.bb.dequant(p3q, l5q)
        return p3q, l5q, list(neck_np.jalankan(self.neck, l4f, l5f))

    def jalan(self, rgb):
        p3q, l5q, feats = self.fitur(rgb)
        fq = self.hd.quant(feats)
        return dict(p3q=p3q, l5q=l5q, feats=feats, fq=fq, rows=self.hd.jalan(fq))
