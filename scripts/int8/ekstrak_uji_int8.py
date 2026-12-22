"""
ekstrak_uji_int8.py - Data uji + golden BIT-EXACT untuk jalur INT8
  --mode conv : rtl/int8/conv_kxk_int8.sv
  --mode c3k2 : rtl/int8/c3k2_int8.sv
  --mode chain: rtl/int8/backbone_l0_l5_int8.sv (layer 0..5, butuh --yolo)

Model integer satu Conv (sama persis dengan RTL):
  acc = b_i32[oc] + sum(x_i8 * w_i8)                         (padding = zi, stride S)
  pre = clip((acc * M[oc] + 2^(SH[oc]-1)) >> SH[oc], -128, 127)
  y   = LUT[pre + 128]

Kalibrasi (bobot simetris per saluran, aktivasi per tensor), dari aktivasi float:
  x_f     = (x_q - zi) * s_in        masukan; zi = zero point = nilai padding (file *.pad.hex)
  s_w[oc] = max|w[oc]| / 127
  pra-aktivasi: rentang [max(min, PRE_LO), max] -> int8, zero point dilipat ke bias
  keluaran SiLU: rentang [min, max] -> int8 (ASYM_OUT), y_f = (y_q - zo) * s_out
  b_i32   = round(b / (s_in*s_w) + zp_pra / rasio) - zi * sum(w_q[oc])
  M, SH   = pendekatan rasio = s_in*s_w[oc]/s_mid sebagai M / 2^SH (M <= 65535)
  LUT[i]  = round(SiLU((i-128-zp_pra)*s_mid) / s_out) + zo
  PRE_LO = None dan ASYM_OUT = False memberi skema simetris lama (zi = zo = 0).

C3k2: keluaran cv1, keluaran m.cv2, dan z = y1 + m.cv2(...) memakai satu skala dan zero point
bersama (s_a, z_a), sehingga residual = sat8(y1_q + u_q - z_a), dan concat [y0, y1, z] masuk cv2
tanpa requant.

Keluaran (dari root repo):
  i8_input.hex, i8_gold.hex, i8_ref.npy, tb_cfg_int8.svh, dan bobot:
    conv : i8_{w,b,m,s,lut,pad}.hex
    c3k2 : {PREFIX}.{cv1,m0.cv1,m0.cv2,cv2}.{w,b,m,s,lut,pad}.hex   (PREFIX default L2i8)
    chain: L0i8.*, L1i8.*, L2i8.*.*, L3i8.*, L4i8.*.*, L5i8.*;
           i8_gold.hex = P3 (layer 4), i8_gold2.hex = layer 5

Contoh:
  python scripts/int8/ekstrak_uji_int8.py --kernel 3 --stride 2 --in-ch 3 --out-ch 16 --size 16
  python scripts/int8/ekstrak_uji_int8.py --layer 0 --yolo yolo26n.pt --image assets/gambar_tes.jpeg --size 64
  python scripts/int8/ekstrak_uji_int8.py --mode c3k2 --size 12
  python scripts/int8/ekstrak_uji_int8.py --mode c3k2 --layer 2 --yolo yolo26n.pt --image assets/gambar_tes.jpeg --size 128
  python scripts/int8/ekstrak_uji_int8.py --mode chain --yolo yolo26n.pt --image assets/gambar_tes.jpeg --size 64
  python scripts/int8/ekstrak_uji_int8.py --mode chain --yolo yolo26n.pt --image assets/gambar_tes.jpeg --size 64 \
      --calib data_kalibrasi/*.jpg --calib-file kalibrasi_64.npy     (rentang tetap dari gambar lain)
Lalu: vsim -c -do sim/run_sim_int8.do
"""
import argparse

import numpy as np

MAXSH = 63
# Persentil |aktivasi| untuk kalibrasi skala (100 = nilai maksimum).
# Nilai < 100 memotong pencilan: resolusi lebih halus, sebagian kecil nilai tersaturasi.
AMAX_PCT = 100.0
# Batas bawah rentang pra-aktivasi (sebelum SiLU). None = simetris [-amax, amax] seperti semula.
# Contoh -8.0: rentang [max(min, -8), max], zero point dilipat ke bias (RTL tidak berubah).
PRE_LO = -4.0
# Keluaran SiLU asimetris per tensor (zero point zo): rentang [min, maks] keluaran, bukan [-maks, maks].
# SiLU >= -0,28, jadi format simetris membuang hampir separuh kode int8. Lapisan berikutnya memakai
# zo sebagai nilai padding (file *.pad.hex) dan koreksi -zo*sum(w) dilipat ke biasnya.
ASYM_OUT = True


# Kalibrasi tetap: None = rentang dari gambar yang sedang diproses.
# dict(mode="record"|"apply", vals=[...], i=0): rentang dicatat dari kumpulan gambar kalibrasi
# (maksimum antar gambar), lalu dipakai apa adanya untuk gambar lain. Urutan pemanggilan amax()
# selalu sama untuk arsitektur yang sama, jadi indeks pemanggilan = kunci rentang.
_CAL = None


def amax(a):
    if _CAL is not None and _CAL["mode"] == "apply":
        v = _CAL["vals"][_CAL["i"]]
        _CAL["i"] += 1
        return v
    a = np.abs(np.asarray(a))
    v = a.max() if AMAX_PCT >= 100 else np.percentile(a, AMAX_PCT)
    v = max(float(v), 1e-12)
    if _CAL is not None:
        i = _CAL["i"]
        if i < len(_CAL["vals"]):
            _CAL["vals"][i] = max(_CAL["vals"][i], v)
        else:
            _CAL["vals"].append(v)
        _CAL["i"] += 1
    return v


def rekam_kalibrasi(path, images, size):
    """Rentang aktivasi backbone dari kumpulan gambar kalibrasi (maksimum antar gambar)."""
    global _CAL
    _CAL = dict(mode="record", vals=[], i=0)
    try:
        for im in images:
            chain_build(path, im, size)
        return list(_CAL["vals"])
    finally:
        _CAL = None


def pakai_kalibrasi(vals):
    """vals = hasil rekam_kalibrasi(); None = kembali ke kalibrasi per gambar."""
    global _CAL
    _CAL = None if vals is None else dict(mode="apply", vals=list(vals), i=0)


def silu(x):
    return x / (1.0 + np.exp(-x))


def conv_float(x, w, b, k, s):
    p = k // 2
    xp = np.pad(x, ((0, 0), (p, p), (p, p)))
    oh = (x.shape[1] + 2 * p - k) // s + 1
    ow = (x.shape[2] + 2 * p - k) // s + 1
    out = np.zeros((w.shape[0], oh, ow)) + b[:, None, None]
    for ky in range(k):
        for kx in range(k):
            out += np.einsum("oc,chw->ohw", w[:, :, ky, kx], xp[:, ky:ky + s * oh:s, kx:kx + s * ow:s])
    return out


def conv_int(x_q, w_q, b_q, k, s, pad=0):
    p = k // 2
    xp = np.pad(x_q.astype(np.int64), ((0, 0), (p, p), (p, p)), constant_values=pad)
    oh = (x_q.shape[1] + 2 * p - k) // s + 1
    ow = (x_q.shape[2] + 2 * p - k) // s + 1
    acc = np.zeros((w_q.shape[0], oh, ow), dtype=np.int64) + b_q[:, None, None]
    for ky in range(k):
        for kx in range(k):
            acc += np.einsum("oc,chw->ohw", w_q[:, :, ky, kx].astype(np.int64),
                             xp[:, ky:ky + s * oh:s, kx:kx + s * ow:s])
    assert acc.min() >= -2**31 and acc.max() < 2**31, "akumulator melebihi 32 bit"
    return acc


def out_range(*arrs):
    """Skala dan zero point keluaran: simetris (zo = 0) atau asimetris [min, maks] bila ASYM_OUT."""
    if not ASYM_OUT:
        return max(amax(a) for a in arrs) / 127, 0
    hi = max(amax(np.maximum(a, 0)) for a in arrs)
    lo = -max(amax(np.minimum(a, 0)) for a in arrs)
    so = (hi - lo) / 255
    return so, int(-128 - np.round(lo / so))


def calib(xf, w, b, k, s, s_in, s_out=None, use_silu=True, zi=0, zo=None):
    """Parameter INT8 satu Conv. xf = masukan float (untuk rentang), s_in/zi = skala dan zero point
    masukan int8 (x_f = (x_q - zi) * s_in), s_out/zo = paksa skala/zero point keluaran."""
    s_w = np.maximum(np.abs(w).reshape(w.shape[0], -1).max(axis=1), 1e-12) / 127
    pre_f = conv_float(xf, w, b, k, s)
    out_f = silu(pre_f) if use_silu else pre_f
    zp = 0
    if use_silu and PRE_LO is not None:
        # Rentang pra-aktivasi asimetris [lo, hi]: SiLU(x < PRE_LO) ~ 0, jadi ekor negatif dipotong
        hi = amax(np.maximum(pre_f, 0))
        lo = max(-amax(np.minimum(pre_f, 0)), PRE_LO)
        s_mid = (hi - lo) / 255
        zp = int(-128 - np.round(lo / s_mid))
    else:
        s_mid = amax(pre_f) / 127
    if s_out is None:
        if use_silu:
            s_out, zo = out_range(out_f)
        else:
            s_out, zo = s_mid, 0
    zo = 0 if zo is None else zo

    w_q = np.clip(np.round(w / s_w[:, None, None, None]), -127, 127).astype(np.int64)
    ratio = s_in * s_w / s_mid
    # zero point pra-aktivasi dilipat ke bias: (acc + zp/ratio) * ratio = acc*ratio + zp
    # padding = zi, jadi sum(w*(x - zi)) = sum(w*x) - zi*sum(w) berlaku juga di tepi gambar
    b_q = (np.round(b / (s_in * s_w) + zp / ratio).astype(np.int64)
           - zi * w_q.reshape(w_q.shape[0], -1).sum(axis=1))
    sh = np.clip(np.floor(np.log2(65535.0 / ratio)), 1, MAXSH).astype(np.int64)
    m = np.clip(np.round(ratio * 2.0 ** sh), 0, 65535).astype(np.int64)
    q = np.arange(-128, 128)
    if use_silu:
        lut = np.clip(np.round(silu((q - zp) * s_mid) / s_out) + zo, -128, 127).astype(np.int64)
    else:
        lut = np.clip(np.round(q * s_mid / s_out) + zo, -128, 127).astype(np.int64)
    return dict(w_q=w_q, b_q=b_q, m=m, sh=sh, lut=lut, k=k, s=s, zp=zp, zi=zi, zo=zo,
                s_in=s_in, s_mid=s_mid, s_out=s_out, out_f=out_f)


def run(x_q, P):
    """Jalankan satu Conv INT8 (bit-exact dengan RTL)."""
    acc = conv_int(x_q, P["w_q"], P["b_q"], P["k"], P["s"], P["zi"])
    mm = P["m"][:, None, None]
    sh = P["sh"][:, None, None]
    pre = np.clip((acc * mm + (np.int64(1) << (sh - 1))) >> sh, -128, 127)
    return P["lut"][pre + 128]


def quant_in(x):
    s_in = max(np.abs(x).max(), 1e-12) / 127
    return np.clip(np.round(x / s_in), -127, 127).astype(np.int64), s_in


# ---------------------------------------------------------------------------
# C3k2
# ---------------------------------------------------------------------------
def c3k2_float(x, W):
    a = silu(conv_float(x, *W["cv1"], 1, 1))
    C = a.shape[0] // 2
    y0, y1 = a[:C], a[C:]
    t = silu(conv_float(y1, *W["m0.cv1"], 3, 1))
    u = silu(conv_float(t, *W["m0.cv2"], 3, 1))
    z = y1 + u
    out = silu(conv_float(np.concatenate([y0, y1, z]), *W["cv2"], 1, 1))
    return dict(a=a, y1=y1, t=t, u=u, z=z, out=out, C=C)


def c3k2_build(x, W, x_q=None, s_x=None, z_x=0):
    """x = masukan float (rentang kalibrasi); x_q/s_x/z_x = masukan int8 dari layer sebelumnya.
    a, u, z memakai satu skala s_a dan satu zero point z_a: z_q = sat8(y1_q + u_q - z_a)."""
    F = c3k2_float(x, W)
    C = F["C"]
    if x_q is None:
        x_q, s_x = quant_in(x)
    s_a, z_a = out_range(F["a"], F["u"], F["z"])

    P = {}
    P["cv1"] = calib(x, *W["cv1"], 1, 1, s_x, s_out=s_a, zi=z_x, zo=z_a)
    a_q = run(x_q, P["cv1"])
    y1_q = a_q[C:]
    P["m0.cv1"] = calib(F["y1"], *W["m0.cv1"], 3, 1, s_a, zi=z_a)
    t_q = run(y1_q, P["m0.cv1"])
    P["m0.cv2"] = calib(F["t"], *W["m0.cv2"], 3, 1, P["m0.cv1"]["s_out"], s_out=s_a,
                        zi=P["m0.cv1"]["zo"], zo=z_a)
    u_q = run(t_q, P["m0.cv2"])
    zsum = y1_q + u_q - z_a
    z_q = np.clip(zsum, -128, 127)
    cat_q = np.concatenate([a_q, z_q])
    cat_f = np.concatenate([F["a"], F["z"]])
    P["cv2"] = calib(cat_f, *W["cv2"], 1, 1, s_a, zi=z_a)
    y_q = run(cat_q, P["cv2"])
    return dict(x_q=x_q, y_q=y_q, P=P, ref=F["out"], s_out=P["cv2"]["s_out"], z_out=P["cv2"]["zo"],
                s_a=s_a, z_a=z_a, sat=int((np.abs(zsum) > 127).sum()))


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def hwc(a):
    return np.ascontiguousarray(np.asarray(a).transpose(1, 2, 0))


def write_hex(values, fn, digits, quiet=False):
    mask = (1 << (4 * digits)) - 1
    flat = np.asarray(values, dtype=np.int64).reshape(-1) & mask
    with open(fn, "w") as f:
        f.write("\n".join(f"{int(v):0{digits}x}" for v in flat) + "\n")
    if not quiet:
        print(f"  Tersimpan: {fn:<22} ({flat.size} baris)")


def write_params(P, stem, quiet=False):
    write_hex(P["w_q"], f"{stem}w.hex", 2, quiet)
    write_hex(P["b_q"], f"{stem}b.hex", 8, quiet)
    write_hex(P["m"], f"{stem}m.hex", 4, quiet)
    write_hex(P["sh"], f"{stem}s.hex", 2, quiet)
    write_hex(P["lut"], f"{stem}lut.hex", 2, quiet)
    write_hex([P["zi"]], f"{stem}pad.hex", 2, quiet)


def write_cfg(d):
    with open("tb_cfg_int8.svh", "w") as f:
        f.write("// Dibangkitkan otomatis oleh scripts/int8/ekstrak_uji_int8.py - JANGAN diedit\n")
        f.write("// TB8_MODE: 0 = conv_kxk_int8, 1 = c3k2_int8, 2 = backbone_l0_l5_int8\n")
        for key, v in d.items():
            if key == "PREFIX":
                f.write(f'localparam TB8_PREFIX = "{v}";\n')
            else:
                f.write(f"localparam int TB8_{key:<6}= {v};\n")
    print("  Tersimpan: tb_cfg_int8.svh")


def report(y_q, s_out, ref, zo=0):
    y = (y_q - zo) * s_out
    err = np.abs(y - ref)
    rel = np.linalg.norm(y - ref) / max(np.linalg.norm(ref), 1e-12)
    print(f"  INT8 vs float: err maks {err.max():.3e} ({err.max() / s_out:.1f} LSB keluaran), relatif {rel:.2e}")


def pick_par(n, want):
    """Pembagi terbesar dari n yang tidak melebihi want."""
    return max(d for d in range(1, max(want, 1) + 1) if n % d == 0)


# ---------------------------------------------------------------------------
# yolo26n
# ---------------------------------------------------------------------------
def yolo_input(path, layer, image, size):
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    from PIL import Image
    from ultralytics import YOLO

    net = YOLO(path).model
    net.fuse()
    net.eval()
    seq = net.model
    for i in range(layer + 1):
        if seq[i].f != -1:
            raise SystemExit(f"layer {layer}: rantai sebelum layer ini tidak berurutan, pilih layer 0..9")
    img = Image.open(image).convert("RGB").resize((size, size))
    t = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        for i in range(layer):
            t = seq[i](t)
        ref = seq[layer](t)[0].double().numpy()
    return seq[layer], t[0].double().numpy(), ref


def wb(conv):
    return (conv.conv.weight.detach().double().numpy(), conv.conv.bias.detach().double().numpy())


def chain_build(path, image, size):
    """Backbone layer 0..5: kalibrasi berantai, skala keluaran layer n = skala masukan layer n+1."""
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    from PIL import Image
    from ultralytics import YOLO

    if size % 16:
        raise SystemExit("--size harus kelipatan 16")
    if _CAL is not None:
        _CAL["i"] = 0
    net = YOLO(path).model
    net.fuse()
    net.eval()
    seq = net.model
    img = Image.open(image).convert("RGB").resize((size, size))
    t = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        refs = []
        for i in range(6):
            t = seq[i](t)
            refs.append(t[0].double().numpy())

    x = np.asarray(img, dtype=np.float64).transpose(2, 0, 1) / 255.0
    # Skala masukan tetap 1/127: piksel 0..255 -> int8 0..127
    s = 1.0 / 127
    x_q = np.clip(np.round(x / s), -127, 127).astype(np.int64)
    xf, xq, z = x, x_q, 0
    files, stats = {}, []
    for i in range(6):
        m = seq[i]
        if i in (2, 4):
            W = {"cv1": wb(m.cv1), "m0.cv1": wb(m.m[0].cv1), "m0.cv2": wb(m.m[0].cv2), "cv2": wb(m.cv2)}
            r = c3k2_build(xf, W, xq, s, z)
            for n in ("cv1", "m0.cv1", "m0.cv2", "cv2"):
                files[f"L{i}i8.{n}."] = r["P"][n]
            yq, s, z, yf = r["y_q"], r["s_out"], r["z_out"], r["ref"]
        else:
            w, b = wb(m)
            P = calib(xf, w, b, m.conv.kernel_size[0], m.conv.stride[0], s, zi=z)
            files[f"L{i}i8."] = P
            yq, s, z, yf = run(xq, P), P["s_out"], P["zo"], P["out_f"]
        rel = np.linalg.norm((yq - z) * s - refs[i]) / np.linalg.norm(refs[i])
        stats.append((i, yq.shape, np.abs(yf - refs[i]).max(), rel))
        if i == 4:
            p3 = (yq, s, refs[i], z)
        xf, xq = yf, yq
    # p3, l5 = (int8, skala, acuan float, zero point): float = (int8 - zero point) * skala
    return dict(x_q=x_q, files=files, stats=stats, p3=p3, l5=(yq, s, refs[5], z))


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["conv", "c3k2", "chain"], default="conv")
    ap.add_argument("--kernel", type=int, default=3, choices=[1, 3])
    ap.add_argument("--stride", type=int, default=2, choices=[1, 2])
    ap.add_argument("--in-ch", type=int, default=None)
    ap.add_argument("--out-ch", type=int, default=None)
    ap.add_argument("--size", type=int, default=16, help="lebar = tinggi input")
    ap.add_argument("--par-ic", type=int, default=1)
    ap.add_argument("--par-oc", type=int, default=1)
    ap.add_argument("--no-silu", action="store_true")
    ap.add_argument("--layer", type=int, default=None, help="layer yolo26n (conv: 0..9, c3k2: 2 atau 4)")
    ap.add_argument("--yolo", type=str, default=None)
    ap.add_argument("--image", type=str, default=None)
    ap.add_argument("--prefix", type=str, default="L2i8", help="awalan file bobot mode c3k2")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--calib", nargs="+", default=None,
                    help="mode chain: gambar kalibrasi (rentang tetap, bukan dari --image)")
    ap.add_argument("--calib-file", type=str, default=None,
                    help="mode chain: rentang kalibrasi tersimpan (.npy); dibuat bila --calib juga diberikan")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    if a.mode != "chain" and a.yolo is not None and (a.layer is None or a.image is None):
        raise SystemExit("--yolo butuh --layer dan --image")

    print("=" * 66)
    if a.mode == "conv":
        if a.yolo is not None:
            mod, x, ref_torch = yolo_input(a.yolo, a.layer, a.image, a.size)
            if type(mod).__name__ != "Conv":
                raise SystemExit(f"layer {a.layer} adalah {type(mod).__name__}, bukan Conv")
            w, b = wb(mod)
            k, s = mod.conv.kernel_size[0], mod.conv.stride[0]
            print(f" Data uji INT8 conv - yolo26n layer {a.layer} (bobot dan aktivasi asli)")
        else:
            k, s = a.kernel, a.stride
            ci, co = a.in_ch or 3, a.out_ch or 16
            x = rng.standard_normal((ci, a.size, a.size))
            w = rng.standard_normal((co, ci, k, k)) / np.sqrt(ci * k * k)
            b = 0.1 * rng.standard_normal(co)
            ref_torch = None
            print(" Data uji INT8 conv - bobot acak")
        print("=" * 66)
        if k == 1 and s != 1:
            raise SystemExit("kernel 1 hanya mendukung stride 1")

        x_q, s_in = quant_in(x)
        P = calib(x, w, b, k, s, s_in, use_silu=not a.no_silu)
        y_q = run(x_q, P)
        co, ci = w.shape[:2]
        oh, ow = y_q.shape[1:]
        print(f"  {ci} ch x {x.shape[1]} x {x.shape[2]}  ->  {co} ch x {oh} x {ow}, K={k} S={s}")
        print(f"  skala: s_in={s_in:.3e}  s_mid={P['s_mid']:.3e}  s_out={P['s_out']:.3e}")
        report(y_q, P["s_out"], P["out_f"], P["zo"])
        if ref_torch is not None:
            print(f"  Cek model float vs PyTorch: selisih maks {np.abs(P['out_f'] - ref_torch).max():.2e} (harus sangat kecil)")

        write_hex(hwc(x_q), "i8_input.hex", 2)
        write_params(P, "i8_")
        write_hex(hwc(y_q), "i8_gold.hex", 2)
        np.save("i8_ref.npy", hwc(P["out_f"]))
        write_cfg(dict(MODE=0, IN_W=x.shape[2], IN_H=x.shape[1], IN_CH=ci, OUT_W=ow, OUT_H=oh, OUT_CH=co,
                       K=k, S=s, PIC=pick_par(ci, a.par_ic), POC=pick_par(co, a.par_oc),
                       O2_W=1, O2_H=1, O2_CH=1,
                       C=1, CB=1, P1I=1, P1O=1, PM1I=1, PM1O=1, PM2I=1, PM2O=1, P2I=1, P2O=1,
                       PREFIX=a.prefix))

    elif a.mode == "chain":
        if a.yolo is None or a.image is None:
            raise SystemExit("mode chain butuh --yolo dan --image")
        print(f" Data uji INT8 backbone layer 0..5 - yolo26n, {a.size}x{a.size}")
        print("=" * 66)
        if a.calib:
            vals = rekam_kalibrasi(a.yolo, a.calib, a.size)
            print(f"  Kalibrasi tetap dari {len(a.calib)} gambar ({len(vals)} rentang)")
            if a.calib_file:
                np.save(a.calib_file, np.array(vals))
                print(f"  Tersimpan: {a.calib_file}")
            pakai_kalibrasi(vals)
        elif a.calib_file:
            pakai_kalibrasi(np.load(a.calib_file).tolist())
            print(f"  Kalibrasi tetap dari {a.calib_file}")
        r = chain_build(a.yolo, a.image, a.size)
        pakai_kalibrasi(None)
        print("  layer  bentuk            float vs PyTorch   INT8 vs PyTorch (relatif)")
        for i, shp, df, rel in r["stats"]:
            print(f"  L{i}     {str(tuple(shp)):<17} {df:.2e}           {rel:.2e}")
        write_hex(hwc(r["x_q"]), "i8_input.hex", 2)
        for stem, P in r["files"].items():
            write_params(P, stem, quiet=True)
        print(f"  Tersimpan: {len(r['files']) * 6} file bobot L0i8 .. L5i8")
        p3, l5 = r["p3"][0], r["l5"][0]
        write_hex(hwc(p3), "i8_gold.hex", 2)
        write_hex(hwc(l5), "i8_gold2.hex", 2)
        np.save("i8_ref.npy", hwc(r["p3"][2]))
        np.save("i8_ref2.npy", hwc(r["l5"][2]))
        write_cfg(dict(MODE=2, IN_W=a.size, IN_H=a.size, IN_CH=3,
                       OUT_W=p3.shape[2], OUT_H=p3.shape[1], OUT_CH=p3.shape[0],
                       O2_W=l5.shape[2], O2_H=l5.shape[1], O2_CH=l5.shape[0],
                       K=1, S=1, PIC=1, POC=1, C=1, CB=1, P1I=1, P1O=1, PM1I=1, PM1O=1,
                       PM2I=1, PM2O=1, P2I=1, P2O=1, PREFIX=a.prefix))

    else:  # c3k2
        if a.yolo is not None:
            if a.layer not in (2, 4):
                raise SystemExit("mode c3k2: --layer 2 atau 4")
            mod, x, ref_torch = yolo_input(a.yolo, a.layer, a.image, a.size)
            W = {"cv1": wb(mod.cv1), "m0.cv1": wb(mod.m[0].cv1), "m0.cv2": wb(mod.m[0].cv2), "cv2": wb(mod.cv2)}
            print(f" Data uji INT8 c3k2 - yolo26n layer {a.layer} (bobot dan aktivasi asli)")
        else:
            c1, c2 = a.in_ch or 8, a.out_ch or 8
            C, CB = c2 // 2, c2 // 4
            x = rng.standard_normal((c1, a.size, a.size))

            def rw(o, i, k):
                return (rng.standard_normal((o, i, k, k)) / np.sqrt(i * k * k), 0.1 * rng.standard_normal(o))

            W = {"cv1": rw(2 * C, c1, 1), "m0.cv1": rw(CB, C, 3), "m0.cv2": rw(C, CB, 3), "cv2": rw(c2, 3 * C, 1)}
            ref_torch = None
            print(" Data uji INT8 c3k2 - bobot acak")
        print("=" * 66)

        r = c3k2_build(x, W)
        c1 = x.shape[0]
        C = W["cv1"][0].shape[0] // 2
        CB = W["m0.cv1"][0].shape[0]
        c2 = W["cv2"][0].shape[0]
        print(f"  {c1} ch x {x.shape[1]} x {x.shape[2]}  ->  {c2} ch, C={C} CB={CB}")
        print(f"  skala bersama s_a={r['s_a']:.3e}, s_out={r['s_out']:.3e}, residual tersaturasi: {r['sat']} nilai")
        report(r["y_q"], r["s_out"], r["ref"], r["z_out"])
        if ref_torch is not None:
            print(f"  Cek model float vs PyTorch: selisih maks {np.abs(r['ref'] - ref_torch).max():.2e} (harus sangat kecil)")

        write_hex(hwc(r["x_q"]), "i8_input.hex", 2)
        for n in ("cv1", "m0.cv1", "m0.cv2", "cv2"):
            write_params(r["P"][n], f"{a.prefix}.{n}.", quiet=True)
        print(f"  Tersimpan: 24 file bobot {a.prefix}.{{cv1,m0.cv1,m0.cv2,cv2}}.{{w,b,m,s,lut,pad}}.hex")
        write_hex(hwc(r["y_q"]), "i8_gold.hex", 2)
        np.save("i8_ref.npy", hwc(r["ref"]))
        write_cfg(dict(MODE=1, IN_W=x.shape[2], IN_H=x.shape[1], IN_CH=c1,
                       OUT_W=x.shape[2], OUT_H=x.shape[1], OUT_CH=c2, O2_W=1, O2_H=1, O2_CH=1,
                       K=1, S=1, PIC=1, POC=1, C=C, CB=CB,
                       # PAR sama dengan preset backbone_l0_l5.sv bila jumlah saluran mengizinkan
                       P1I=pick_par(c1, 8), P1O=pick_par(2 * C, 2), PM1I=pick_par(C, 4), PM1O=1,
                       PM2I=pick_par(CB, 4), PM2O=1, P2I=pick_par(3 * C, 16), P2O=pick_par(c2, 4),
                       PREFIX=a.prefix))

    print("\nLanjut: vsim -c -do sim/run_sim_int8.do")


if __name__ == "__main__":
    main()
