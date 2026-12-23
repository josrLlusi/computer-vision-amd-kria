"""
neck_np.py - Layer 6-22 YOLO26n (sisa backbone + neck) dalam numpy murni, untuk PS di KV260.

Hanya butuh numpy (tanpa torch), jadi bisa jalan di PYNQ. Bobot (BatchNorm sudah dilebur) dan
struktur jaringan dibaca dari neck_w.npz buatan ekspor_neck.py.

    w = muat("neck_w.npz")
    p3, p4, p5 = jalankan(w, l4, l5)     # l4: (128,40,40), l5: (128,20,20) float32, CHW
                                         # p3: (64,40,40), p4: (128,20,20), p5: (256,10,10)

Semua tensor CHW float32. Konvolusi memakai im2col + matmul (BLAS), bukan loop per piksel.
"""
import json

import numpy as np


def muat(path):
    z = np.load(path, allow_pickle=False)
    spec = json.loads(str(z["__spec__"]))
    w = {k: z[k] for k in z.files if k != "__spec__"}
    return dict(spec=spec, w=w)


def _silu(x):
    return x / (1.0 + np.exp(-x))


def _conv(W, pfx, x, act):
    """Conv2d (+SiLU). x: (C,H,W). Bobot w: (O,C/g,k,k), bias b: (O,)."""
    w, b = W[pfx + ".w"], W[pfx + ".b"]
    meta = W[pfx + ".m"]                      # [k, s, groups]
    k, s, g = int(meta[0]), int(meta[1]), int(meta[2])
    C, H, Wd = x.shape
    O = w.shape[0]
    p = k // 2
    oh = (H + 2 * p - k) // s + 1
    ow = (Wd + 2 * p - k) // s + 1
    if g == 1:
        if k == 1 and s == 1:
            y = w.reshape(O, C) @ x.reshape(C, H * Wd)
        else:
            xp = np.pad(x, ((0, 0), (p, p), (p, p)))
            cols = np.empty((C, k, k, oh, ow), dtype=x.dtype)
            for ky in range(k):
                for kx in range(k):
                    cols[:, ky, kx] = xp[:, ky:ky + s * oh:s, kx:kx + s * ow:s]
            y = w.reshape(O, C * k * k) @ cols.reshape(C * k * k, oh * ow)
        y = y.reshape(O, oh, ow)
    else:                                     # depthwise (groups = C = O)
        assert g == C == O and s == 1
        xp = np.pad(x, ((0, 0), (p, p), (p, p)))
        y = np.zeros((O, oh, ow), dtype=x.dtype)
        for ky in range(k):
            for kx in range(k):
                y += w[:, 0, ky, kx][:, None, None] * xp[:, ky:ky + oh, kx:kx + ow]
    y = y + b[:, None, None]
    return _silu(y) if act else y


def _maxpool5(x):
    """MaxPool2d(5, stride 1, padding 2), dipisah per sumbu (hasil sama)."""
    C, H, W = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (2, 2)), constant_values=-np.inf)
    r = xp[:, :, 0:W]
    for d in range(1, 5):
        r = np.maximum(r, xp[:, :, d:d + W])
    xp = np.pad(r, ((0, 0), (2, 2), (0, 0)), constant_values=-np.inf)
    r = xp[:, 0:H]
    for d in range(1, 5):
        r = np.maximum(r, xp[:, d:d + H])
    return r


def _softmax(a):
    a = a - a.max(axis=-1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=-1, keepdims=True)


def _mod(W, node, x):
    t = node["t"]
    p = node["p"]
    if t == "Conv":
        return _conv(W, p, x, node["act"])
    if t == "Bottleneck":
        y = _mod(W, node["cv2"], _mod(W, node["cv1"], x))
        return x + y if node["add"] else y
    if t == "Seq":
        for n in node["m"]:
            x = _mod(W, n, x)
        return x
    if t == "C3":                             # C3 / C3k
        a = _mod(W, node["m"], _mod(W, node["cv1"], x))
        return _mod(W, node["cv3"], np.concatenate([a, _mod(W, node["cv2"], x)]))
    if t == "C2f":                            # C2f / C3k2
        y = _mod(W, node["cv1"], x)
        c = y.shape[0] // 2
        ys = [y[:c], y[c:]]
        for n in node["m"]:
            ys.append(_mod(W, n, ys[-1]))
        return _mod(W, node["cv2"], np.concatenate(ys))
    if t == "SPPF":
        ys = [_mod(W, node["cv1"], x)]
        for _ in range(node["n"]):
            ys.append(_maxpool5(ys[-1]))
        y = _mod(W, node["cv2"], np.concatenate(ys))
        return y + x if node["add"] else y
    if t == "Attention":
        C, H, Wd = x.shape
        N = H * Wd
        nh, kd, hd = node["nh"], node["kd"], node["hd"]
        qkv = _mod(W, node["qkv"], x).reshape(nh, 2 * kd + hd, N)
        q, k, v = qkv[:, :kd], qkv[:, kd:2 * kd], qkv[:, 2 * kd:]
        attn = _softmax(np.matmul((q * node["scale"]).transpose(0, 2, 1), k))     # (nh, N, N)
        o = np.matmul(v, attn.transpose(0, 2, 1)).reshape(C, H, Wd)
        o = o + _mod(W, node["pe"], v.reshape(C, H, Wd))
        return _mod(W, node["proj"], o)
    if t == "PSABlock":
        a = _mod(W, node["attn"], x)
        x = x + a if node["add"] else a
        f = _mod(W, node["ffn"], x)
        return x + f if node["add"] else f
    if t == "C2PSA":
        y = _mod(W, node["cv1"], x)
        c = node["c"]
        a, b = y[:c], y[c:]
        b = _mod(W, node["m"], b)
        return _mod(W, node["cv2"], np.concatenate([a, b]))
    if t == "Upsample":
        f = node["f"]
        return x.repeat(f, axis=1).repeat(f, axis=2)
    raise ValueError(f"modul tidak dikenal: {t}")


def jalankan(net, l4, l5, simpan=None):
    """Layer 6-22. l4 = keluaran layer 4 (P3 backbone), l5 = keluaran layer 5. Kembali (p3, p4, p5)
    = keluaran layer 16, 19, 22 (masukan Detect). simpan: dict opsional untuk keluaran tiap layer."""
    spec, W = net["spec"], net["w"]
    dt = np.float32
    y = {4: np.asarray(l4, dt), 5: np.asarray(l5, dt)}
    x = y[5]
    for L in spec["layers"]:
        f = L["f"]
        if f != -1:
            x = y[f] if isinstance(f, int) else [x if j == -1 else y[j] for j in f]
        if L["t"] == "Concat":
            x = np.concatenate(x)
        else:
            x = _mod(W, L["node"], x)
        y[L["i"]] = x
        if simpan is not None:
            simpan[L["i"]] = x
    return tuple(y[i] for i in spec["out"])
