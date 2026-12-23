"""
neck_int8.py - Model integer INT8 layer 6-22 YOLO26n (sisa backbone + neck), acuan bit-exact untuk tahap 2
(layer 6-22 di PL). Aturan kuantisasi sama dengan backbone L0-L5 (ekstrak_uji_int8.py):
bobot simetris per saluran keluaran, aktivasi asimetris per tensor (zero point dilipat ke bias), SiLU lewat LUT.

Operasi (= instruksi mesin tahap 2):
  CONV   acc = b_i32[oc] + sum(w_i8 * x_i8)  (k 1/3, stride 1/2, padat atau depthwise, padding = zero point)
         pre = clip((acc * M[oc] + 2^(SH-1)) >> SH, -128, 127);  y = LUT[pre + 128]
         Masukan boleh gabungan beberapa segmen (concat) dengan skala/zero point berbeda (hanya conv 1x1):
         skala segmen dilipat ke bobot (w' = w * s_seg) dan zero point ke bias -> concat = susunan alamat saja.
  ADD    y = clip(((a - za) * Ma + (b - zb) * Mb + 2^(SH-1)) >> SH + zo, -128, 127)
  MAXPOOL 5x5 stride 1, padding -128 (int8 langsung, skala tetap)
  UPSAMPLE 2x nearest: bukan operasi, pandangan alamat (y>>1, x>>1) pada segmen masukan conv berikutnya
  ATTN   per head: S = q^T k (int32), softmax integer:
           d = S - max_baris(S) <= 0;  t = clip((d * Me + 2^(SHe-1)) >> SHe, -255, 0)   (t = logit / ESTEP)
           e = EXP[t + 255] = round(32767 * exp(t * ESTEP))           (u15, LUT 256)
           R = floor((2^30 + jumlah/2) / jumlah)  (satu pembagian per baris)
           p = min((e * R + 2^14) >> 15, 32767)                         (probabilitas u15, skala 1/32768)
         o = sum_j v * p (int32) -> requant int8;  lalu + pe(v) (ADD) dan proj (CONV), seperti ultralytics.
         q, k, v simetris (zero point 0), masing-masing satu skala.

Keluaran L16/L19/L22 memakai skala masukan head tim (simetris), jadi langsung masuk head INT8 tanpa konversi.

Pemakaian (lihat kria/e2e/uji_neck_int8.py):
    N = NeckInt8(net_fused, s_head)            # net_fused = YOLO(pt).model dengan fuse()
    N.kal = Kal("record"); for gambar kalibrasi: N.jalan(l4f, l5f, l4q, s4, z4, l5q, s5, z5)
    N.kal = Kal("apply", vals)                 # rentang tetap
    r = N.jalan(...)                           # r["p3"], r["p4"], r["p5"] int8 (format head), r["ops"] program
"""
import numpy as np

MAXSH = 40
PRE_LO = -4.0           # batas bawah rentang pra-SiLU (sama dengan backbone)
ESTEP = 1.0 / 16        # langkah logit softmax setelah dikurangi maksimum (t = -255 -> exp(-15,9))
EXP_LUT = np.round(32767.0 * np.exp(np.arange(-255, 1) * ESTEP)).astype(np.int64)


class Kal:
    """Rentang kalibrasi. mode None: per gambar; 'record': maksimum antar gambar dicatat per pemanggilan
    (urutan pemanggilan amax tetap untuk arsitektur yang sama); 'apply': pakai nilai tercatat."""

    def __init__(self, mode=None, vals=None, pct=100.0):
        self.mode, self.vals, self.pct, self.i = mode, list(vals or []), pct, 0

    def mulai(self):
        self.i = 0

    def amax(self, a):
        if self.mode == "apply":
            v = self.vals[self.i]
            self.i += 1
            return v
        a = np.abs(np.asarray(a))
        v = max(float(a.max() if self.pct >= 100 else np.percentile(a, self.pct)), 1e-12)
        if self.mode == "record":
            if self.i < len(self.vals):
                self.vals[self.i] = max(self.vals[self.i], v)
            else:
                self.vals.append(v)
            self.i += 1
        return v


def silu(x):
    return x / (1.0 + np.exp(-x))


def _conv_float(x, w, b, k, s, g):
    p = k // 2
    C, H, W = x.shape
    oh, ow = (H + 2 * p - k) // s + 1, (W + 2 * p - k) // s + 1
    xp = np.pad(x, ((0, 0), (p, p), (p, p)))
    out = np.zeros((w.shape[0], oh, ow)) + b[:, None, None]
    for ky in range(k):
        for kx in range(k):
            win = xp[:, ky:ky + s * oh:s, kx:kx + s * ow:s]
            out += (w[:, 0, ky, kx][:, None, None] * win) if g > 1 else np.einsum("oc,chw->ohw", w[:, :, ky, kx], win)
    return out


def _conv_int(xq, wq, bq, k, s, g, pad):
    p = k // 2
    C, H, W = xq.shape
    oh, ow = (H + 2 * p - k) // s + 1, (W + 2 * p - k) // s + 1
    xp = np.pad(xq.astype(np.int64), ((0, 0), (p, p), (p, p)), constant_values=pad)
    acc = np.zeros((wq.shape[0], oh, ow), dtype=np.int64) + bq[:, None, None]
    for ky in range(k):
        for kx in range(k):
            win = xp[:, ky:ky + s * oh:s, kx:kx + s * ow:s]
            acc += (wq[:, 0, ky, kx][:, None, None] * win) if g > 1 else np.einsum("oc,chw->ohw", wq[:, :, ky, kx], win)
    assert acc.min() >= -2**31 and acc.max() < 2**31, "akumulator melebihi 32 bit"
    return acc


def _ms(ratio, mmax=65535):
    """ratio (array) -> M (<= mmax), SH dengan ratio ~ M / 2^SH."""
    ratio = np.asarray(ratio, dtype=np.float64)
    sh = np.clip(np.floor(np.log2(mmax / np.maximum(ratio, 1e-30))), 1, MAXSH).astype(np.int64)
    return np.clip(np.round(ratio * 2.0 ** sh), 0, mmax).astype(np.int64), sh


def _rshift_round(v, sh):
    return (v + (np.int64(1) << (sh - 1))) >> sh


class T:
    """Tensor ganda: float (rentang kalibrasi) + int8 dengan skala s dan zero point z: f ~ (q - z) * s.
    tid = nama tensor tersimpan; coff = offset saluran (pandangan hasil split); up = pandangan upsample 2x."""

    def __init__(self, f, q, s, z, tid=None, coff=0, up=False):
        self.f, self.q, self.s, self.z = f, np.asarray(q, dtype=np.int64), float(s), int(z)
        self.tid, self.coff, self.up = tid, coff, up

    def kanal(self, a, b):
        return T(self.f[a:b], self.q[a:b], self.s, self.z, self.tid, self.coff + a, self.up)

    def ref(self):
        return dict(t=self.tid, coff=self.coff, c=int(self.q.shape[0]), up=self.up)


class NeckInt8:
    def __init__(self, net, s_head, kal=None):
        """net = model ultralytics yang sudah fuse(); s_head = [s_in P3, P4, P5] head tim (simetris)."""
        self.seq = net.model
        self.s_head = [float(v) for v in s_head]
        self.kal = kal or Kal()

    # ---- rentang ---------------------------------------------------------------------------------
    def _rentang(self, f, sim=False):
        if sim:
            return self.kal.amax(f) / 127, 0
        hi = self.kal.amax(np.maximum(f, 0))
        lo = -self.kal.amax(np.minimum(f, 0))
        so = max(hi - lo, 1e-12) / 255
        return so, int(np.clip(-128 - np.round(lo / so), -128, 127))

    # ---- operasi -----------------------------------------------------------------------------------
    def conv(self, nama, mod, xs, out=None, sim=False):
        """mod = Conv ultralytics (fused). xs = list segmen T (concat). out = (s, z) paksa skala keluaran.
        sim = keluaran simetris (zero point 0)."""
        import torch.nn as nn
        c = mod.conv
        w = c.weight.detach().double().numpy()
        b = c.bias.detach().double().numpy()
        k, s, g = c.kernel_size[0], c.stride[0], c.groups
        act = isinstance(mod.act, nn.SiLU)
        assert len(xs) == 1 or k == 1, "concat hanya untuk conv 1x1"
        xf = np.concatenate([t.f for t in xs])
        xq = np.concatenate([t.q for t in xs])
        s_c = np.concatenate([np.full(t.q.shape[0], t.s) for t in xs])
        z_c = np.concatenate([np.full(t.q.shape[0], t.z, dtype=np.int64) for t in xs])
        wp = w * (s_c[None, :, None, None] if g == 1 else s_c[:, None, None, None])
        s_acc = np.maximum(np.abs(wp).reshape(w.shape[0], -1).max(axis=1), 1e-30) / 127
        wq = np.clip(np.round(wp / s_acc[:, None, None, None]), -127, 127).astype(np.int64)

        pre_f = _conv_float(xf, w, b, k, s, g)
        zp = 0
        if act and PRE_LO is not None:
            hi = self.kal.amax(np.maximum(pre_f, 0))
            lo = max(-self.kal.amax(np.minimum(pre_f, 0)), PRE_LO)
            s_mid = (hi - lo) / 255
            zp = int(-128 - np.round(lo / s_mid))
        else:
            s_mid = self.kal.amax(pre_f) / 127
        out_f = silu(pre_f) if act else pre_f
        so, zo = out if out is not None else self._rentang(out_f, sim)

        ratio = s_acc / s_mid
        if g == 1:
            zfold = (wq * z_c[None, :, None, None]).reshape(w.shape[0], -1).sum(axis=1)
        else:
            zfold = wq.reshape(w.shape[0], -1).sum(axis=1) * z_c
        bq = np.round(b / s_acc + zp / ratio).astype(np.int64) - zfold
        m, sh = _ms(ratio)
        q = np.arange(-128, 128)
        y = silu((q - zp) * s_mid) if act else q * s_mid
        lut = np.clip(np.round(y / so) + zo, -128, 127).astype(np.int64)

        acc = _conv_int(xq, wq, bq, k, s, g, int(xs[0].z))
        pre = np.clip(_rshift_round(acc * m[:, None, None], sh[:, None, None]), -128, 127)
        yq = lut[pre + 128]
        self.ops.append(dict(op="CONV", nama=nama, k=k, s=s, dw=g > 1, cin=xq.shape[0], cout=w.shape[0],
                             hw=xq.shape[1:], seg=[t.q.shape[0] for t in xs], pad=int(xs[0].z),
                             w=wq, b=bq, m=m, sh=sh, lut=lut, s_out=so, z_out=zo,
                             inp=[t.ref() for t in xs], out=nama, out_hw=yq.shape[1:], gold=yq))
        return T(out_f, yq, so, zo, nama)

    def add(self, nama, a, b, out=None):
        yf = a.f + b.f
        so, zo = out if out is not None else self._rentang(yf)
        m, sh = _ms(np.array([a.s / so, b.s / so]))
        sh = int(sh.min())
        ma, mb = int(np.round(a.s / so * 2.0 ** sh)), int(np.round(b.s / so * 2.0 ** sh))
        v = (a.q - a.z) * ma + (b.q - b.z) * mb
        yq = np.clip(_rshift_round(v, sh) + zo, -128, 127)
        self.ops.append(dict(op="ADD", nama=nama, hw=a.q.shape[1:], c=a.q.shape[0], za=a.z, zb=b.z,
                             ma=ma, mb=mb, sh=sh, z_out=zo, s_out=so, inp=[a.ref(), b.ref()], out=nama,
                             out_hw=yq.shape[1:], gold=yq))
        return T(yf, yq, so, zo, nama)

    def maxpool5(self, nama, x):
        def mp(a, padv):
            C, H, W = a.shape
            ap = np.pad(a, ((0, 0), (2, 2), (2, 2)), constant_values=padv)
            r = ap[:, 0:H, 0:W]
            for dy in range(5):
                for dx in range(5):
                    r = np.maximum(r, ap[:, dy:dy + H, dx:dx + W])
            return r
        yq = mp(x.q, -128)
        self.ops.append(dict(op="MAXPOOL5", nama=nama, hw=x.q.shape[1:], c=x.q.shape[0], inp=[x.ref()], out=nama,
                             out_hw=x.q.shape[1:], gold=yq))
        return T(mp(x.f, -np.inf), yq, x.s, x.z, nama)

    def upsample(self, nama, x):
        """Bukan operasi mesin: pandangan alamat (y>>1, x>>1) atas tensor sumber."""
        assert not x.up and x.coff == 0
        r = lambda a: a.repeat(2, axis=1).repeat(2, axis=2)
        return T(r(x.f), r(x.q), x.s, x.z, x.tid, 0, True)

    # ---- attention ------------------------------------------------------------------------------------
    def attention(self, nama, A, x):
        nh, kd, hd = A.num_heads, A.key_dim, A.head_dim
        C, H, W = x.q.shape
        N = H * W
        blk = 2 * kd + hd
        idx = {n: np.concatenate([np.arange(h * blk + o, h * blk + o + d) for h in range(nh)])
               for n, o, d in (("q", 0, kd), ("k", kd, kd), ("v", 2 * kd, hd))}

        class Sub:            # Conv qkv dipecah jadi tiga conv (q, k, v), masing-masing satu skala simetris
            def __init__(s, mod, ii):
                import torch
                s.act = mod.act
                s.conv = torch.nn.Conv2d(mod.conv.in_channels, len(ii), 1)
                s.conv.weight.data = mod.conv.weight.data[ii].clone()
                s.conv.bias.data = mod.conv.bias.data[ii].clone()
        q, k, v = (self.conv(f"{nama}.qkv.{n}", Sub(A.qkv, idx[n]), [x], sim=True) for n in ("q", "k", "v"))
        qf, kf, vf = (t.f.reshape(nh, -1, N) for t in (q, k, v))
        qq, kq, vq = (t.q.reshape(nh, -1, N) for t in (q, k, v))

        # float
        S_f = np.matmul((qf * A.scale).transpose(0, 2, 1), kf)
        P_f = np.exp(S_f - S_f.max(axis=-1, keepdims=True))
        P_f /= P_f.sum(axis=-1, keepdims=True)
        o_f = np.matmul(vf, P_f.transpose(0, 2, 1)).reshape(C, H, W)

        # integer
        c = q.s * k.s * A.scale
        Me, She = _ms(np.array([c / ESTEP]))
        Me, She = int(Me[0]), int(She[0])
        S = np.matmul(qq.transpose(0, 2, 1), kq)                                   # (nh, N, N) int32
        assert np.abs(S).max() < 2**31
        d = S - S.max(axis=-1, keepdims=True)
        t = np.clip(_rshift_round(d * Me, She), -255, 0)
        e = EXP_LUT[t + 255]
        tot = e.sum(axis=-1, keepdims=True)
        R = ((np.int64(1) << 30) + tot // 2) // tot
        p = np.minimum(_rshift_round(e * R, 15), 32767)
        o_acc = np.matmul(vq, p.transpose(0, 2, 1)).reshape(C, H, W)                # int32
        assert np.abs(o_acc).max() < 2**31
        so, zo = self._rentang(o_f)
        mo, sho = _ms(np.array([v.s / 32768.0 / so]))
        mo, sho = int(mo[0]), int(sho[0])
        oq = np.clip(_rshift_round(o_acc * mo, sho) + zo, -128, 127)
        self.ops.append(dict(op="ATTN", nama=nama, nh=nh, kd=kd, hd=hd, n=N, me=Me, she=She, mo=mo, sho=sho,
                             z_out=zo, s_out=so, inp=[q.ref(), k.ref(), v.ref()], out=nama, out_hw=(H, W), c=C, gold=oq))
        o = T(o_f, oq, so, zo, nama)
        pe = self.conv(f"{nama}.pe", A.pe, [v])
        return self.conv(f"{nama}.proj", A.proj, [self.add(f"{nama}.o+pe", o, pe)])

    # ---- modul -------------------------------------------------------------------------------------------
    def bottleneck(self, nama, m, x):
        y = self.conv(f"{nama}.cv2", m.cv2, [self.conv(f"{nama}.cv1", m.cv1, [x])])
        return self.add(f"{nama}.add", x, y) if m.add else y

    def psablock(self, nama, m, x):
        a = self.attention(f"{nama}.attn", m.attn, x)
        x = self.add(f"{nama}.add1", x, a) if m.add else a
        f = self.conv(f"{nama}.ffn1", m.ffn[1], [self.conv(f"{nama}.ffn0", m.ffn[0], [x])])
        return self.add(f"{nama}.add2", x, f) if m.add else f

    def blok(self, nama, m, x):
        t = type(m).__name__
        if t == "Bottleneck":
            return self.bottleneck(nama, m, x)
        if t == "PSABlock":
            return self.psablock(nama, m, x)
        if t == "C3k":
            a = x
            a = self.conv(f"{nama}.cv1", m.cv1, [a])
            for i, b in enumerate(m.m):
                a = self.blok(f"{nama}.m{i}", b, a)
            return self.conv(f"{nama}.cv3", m.cv3, [a, self.conv(f"{nama}.cv2", m.cv2, [x])])
        if t == "Sequential":
            for i, b in enumerate(m):
                x = self.blok(f"{nama}.{i}", b, x)
            return x
        raise ValueError(t)

    def c3k2(self, nama, m, xs, out=None):
        y = self.conv(f"{nama}.cv1", m.cv1, xs)
        c = m.c
        ys = [y.kanal(0, c), y.kanal(c, 2 * c)]
        for i, b in enumerate(m.m):
            ys.append(self.blok(f"{nama}.m{i}", b, ys[-1]))
        return self.conv(f"{nama}.cv2", m.cv2, ys, out=out)

    def sppf(self, nama, m, x):
        ys = [self.conv(f"{nama}.cv1", m.cv1, [x])]
        for i in range(getattr(m, "n", 3)):
            ys.append(self.maxpool5(f"{nama}.mp{i}", ys[-1]))
        y = self.conv(f"{nama}.cv2", m.cv2, ys)
        return self.add(f"{nama}.add", y, x) if getattr(m, "add", False) else y

    def c2psa(self, nama, m, x):
        y = self.conv(f"{nama}.cv1", m.cv1, [x])
        a, b = y.kanal(0, m.c), y.kanal(m.c, 2 * m.c)
        for i, blk in enumerate(m.m):
            b = self.blok(f"{nama}.m{i}", blk, b)
        return self.conv(f"{nama}.cv2", m.cv2, [a, b])

    # ---- jaringan -----------------------------------------------------------------------------------------
    def jalan(self, l4f, l5f, l4q, s4, z4, l5q, s5, z5):
        """l4/l5 = keluaran layer 4 / 5 (float untuk rentang, int8 dari backbone + skala/zero point).
        Kembali dict p3/p4/p5 (int8 simetris skala head), p3f/p4f/p5f (float acuan), ops (program)."""
        self.kal.mulai()
        self.ops = []
        S = self.seq
        hs = [(self.s_head[i], 0) for i in range(3)]
        x4 = T(np.asarray(l4f, np.float64), l4q, s4, z4, "L4")
        x5 = T(np.asarray(l5f, np.float64), l5q, s5, z5, "L5")
        x6 = self.c3k2("L6", S[6], [x5])
        x7 = self.conv("L7", S[7], [x6])
        x8 = self.c3k2("L8", S[8], [x7])
        x9 = self.sppf("L9", S[9], x8)
        x10 = self.c2psa("L10", S[10], x9)
        x11 = self.upsample("L11", x10)
        x13 = self.c3k2("L13", S[13], [x11, x6])                # L12 concat = segmen
        x14 = self.upsample("L14", x13)
        x16 = self.c3k2("L16", S[16], [x14, x4], out=hs[0])     # L15 concat; keluaran P3 skala head
        x17 = self.conv("L17", S[17], [x16])
        x19 = self.c3k2("L19", S[19], [x17, x13], out=hs[1])    # L18 concat; P4
        x20 = self.conv("L20", S[20], [x19])
        x22 = self.c3k2("L22", S[22], [x20, x10], out=hs[2])    # L21 concat; P5
        return dict(p3=x16.q, p4=x19.q, p5=x22.q, p3f=x16.f, p4f=x19.f, p5f=x22.f, ops=self.ops,
                    keluar=[x16.tid, x19.tid, x22.tid], masuk=dict(L4=np.asarray(l4q), L5=np.asarray(l5q)))
