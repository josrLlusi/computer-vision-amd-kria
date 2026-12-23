"""
ekspor_neck.py - Ekspor bobot dan struktur layer 6-22 YOLO26n ke neck_w.npz untuk neck_np.py.

BatchNorm dilebur ke Conv (model.fuse()). Struktur disimpan sebagai JSON di kunci "__spec__",
bobot float32 per Conv: <nama>.w, <nama>.b, <nama>.m (= [kernel, stride, groups]).
Juga memeriksa neck_np terhadap PyTorch pada satu gambar.

Contoh (dari root repo):
  python kria/e2e/ekspor_neck.py --out kria/e2e/data/neck_w.npz
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import neck_np  # noqa: E402


def ekspor(net):
    import torch.nn as nn
    from ultralytics.nn.modules import block as B
    from ultralytics.nn.modules import conv as C

    W = {}

    def node(m, p):
        if isinstance(m, C.Conv):
            c = m.conv
            W[p + ".w"] = c.weight.detach().float().numpy()
            W[p + ".b"] = (c.bias.detach().float().numpy() if c.bias is not None
                           else np.zeros(c.out_channels, np.float32))
            W[p + ".m"] = np.array([c.kernel_size[0], c.stride[0], c.groups], np.int32)
            act = not isinstance(m.act, nn.Identity)
            if act:
                assert isinstance(m.act, nn.SiLU), type(m.act)
            assert c.padding[0] == c.kernel_size[0] // 2 and c.dilation[0] == 1
            return dict(t="Conv", p=p, act=act)
        if isinstance(m, B.Bottleneck):
            return dict(t="Bottleneck", p=p, add=bool(m.add), cv1=node(m.cv1, p + ".cv1"), cv2=node(m.cv2, p + ".cv2"))
        if isinstance(m, B.C3):                      # termasuk C3k
            return dict(t="C3", p=p, cv1=node(m.cv1, p + ".cv1"), cv2=node(m.cv2, p + ".cv2"),
                        cv3=node(m.cv3, p + ".cv3"), m=node(m.m, p + ".m"))
        if isinstance(m, B.C2f):                     # termasuk C3k2
            return dict(t="C2f", p=p, cv1=node(m.cv1, p + ".cv1"), cv2=node(m.cv2, p + ".cv2"),
                        m=[node(s, f"{p}.m{j}") for j, s in enumerate(m.m)])
        if isinstance(m, B.SPPF):
            mp = m.m
            assert mp.kernel_size == 5 and mp.stride == 1 and mp.padding == 2
            return dict(t="SPPF", p=p, n=int(getattr(m, "n", 3)), add=bool(getattr(m, "add", False)),
                        cv1=node(m.cv1, p + ".cv1"), cv2=node(m.cv2, p + ".cv2"))
        if isinstance(m, B.Attention):
            return dict(t="Attention", p=p, nh=m.num_heads, kd=m.key_dim, hd=m.head_dim, scale=float(m.scale),
                        qkv=node(m.qkv, p + ".qkv"), pe=node(m.pe, p + ".pe"), proj=node(m.proj, p + ".proj"))
        if isinstance(m, B.PSABlock):
            return dict(t="PSABlock", p=p, add=bool(m.add), attn=node(m.attn, p + ".attn"), ffn=node(m.ffn, p + ".ffn"))
        if isinstance(m, B.C2PSA):
            return dict(t="C2PSA", p=p, c=m.c, cv1=node(m.cv1, p + ".cv1"), cv2=node(m.cv2, p + ".cv2"),
                        m=node(m.m, p + ".m"))
        if isinstance(m, nn.Sequential):
            return dict(t="Seq", p=p, m=[node(s, f"{p}.{j}") for j, s in enumerate(m)])
        if isinstance(m, nn.Upsample):
            assert m.mode == "nearest"
            return dict(t="Upsample", p=p, f=int(m.scale_factor))
        raise TypeError(f"{p}: {type(m).__name__} belum didukung")

    layers = []
    for m in net.model[6:23]:
        L = dict(i=m.i, f=m.f, t=type(m).__name__)
        if L["t"] != "Concat":
            L["node"] = node(m, f"L{m.i}")
        else:
            assert m.d == 1
        layers.append(L)
    det = net.model[23]
    spec = dict(layers=layers, out=list(det.f))
    return spec, W


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yolo", default=os.path.join(ROOT, "yolo26n.pt"))
    ap.add_argument("--out", default=os.path.join(HERE, "data", "neck_w.npz"))
    ap.add_argument("--image", default=os.path.join(ROOT, "assets", "gambar_tes.jpeg"))
    ap.add_argument("--size", type=int, default=320)
    a = ap.parse_args()

    import torch
    from PIL import Image
    from ultralytics import YOLO

    net = YOLO(a.yolo).model
    net.fuse()
    net.eval()
    spec, W = ekspor(net)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, __spec__=np.array(json.dumps(spec)), **W)
    n_par = sum(v.size for k, v in W.items() if not k.endswith(".m"))
    print(f"Tersimpan: {a.out} ({len(W) // 3} conv, {n_par:,} parameter, {os.path.getsize(a.out)/1e6:.2f} MB)")

    # Periksa terhadap PyTorch
    img = Image.open(a.image).convert("RGB").resize((a.size, a.size))
    t = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    ys = []
    with torch.no_grad():
        x = t
        for m in net.model[:23]:
            if m.f != -1:
                x = ys[m.f] if isinstance(m.f, int) else [x if j == -1 else ys[j] for j in m.f]
            x = m(x)
            ys.append(x)
    nn_ = neck_np.muat(a.out)
    out = neck_np.jalankan(nn_, ys[4][0].numpy(), ys[5][0].numpy())
    for i, o in zip(spec["out"], out):
        r = ys[i][0].numpy()
        print(f"  layer {i}: {tuple(o.shape)}  maks |numpy - torch| = {np.abs(o - r).max():.2e} "
              f"(maks |torch| {np.abs(r).max():.2f})")


if __name__ == "__main__":
    main()
