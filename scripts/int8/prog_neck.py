"""
prog_neck.py - Generator program mesin tahap 2 (layer 6-22 INT8) dan eksekutor acuannya.

rakit(r)        : hasil NeckInt8.jalan() -> Program (instruksi, image DDR, alokasi URAM)
eksekusi(P, ..) : menjalankan Program HANYA dari image yang sudah dienkode (instruksi + par + LUT + bobot),
                  dengan memori aktivasi model URAM. Harus bit-exact dengan neck_int8 -> bukti format benar.

Memori aktivasi (URAM): word 128 bit = 16 saluran int8, HWC: alamat = base + (y*W + x)*Cw + chunk, byte l =
saluran chunk*16 + l (format sama dengan RAM aktivasi head tim dan keluaran DMA backbone).

Pandangan tensor (ref, 3 word):
  w0 = base (alamat word URAM)
  w1 = Cw sumber | coff_chunk << 8 | nch << 16 | up << 24     (up: baca (y>>1, x>>1), upsample 2x)
  w2 = H sumber << 16 | W sumber
Concat = beberapa ref masukan; split = coff; upsample = up. Tidak ada operasi salin.

Instruksi = 32 word u32:
  w0      opcode | k << 4 | s << 8 | dw << 12 | nseg << 16
  w1-3    ref keluaran
  w4-15   ref masukan 0..3
  CONV    w16 = pad(u8) | cout_chunk << 8 ;  w17 = offset blob (byte image) ;  w18 = panjang blob (byte)
  ADD     w16 = za | zb << 8 | zo << 16 | sh << 24 (u8 masing-masing) ;  w17 = ma ;  w18 = mb
  ATTN    masukan q, k, v ;  w16 = nh | kd << 8 | hd << 16 ;  w17 = me ;  w18 = she | sho << 8 | zo << 16 ;  w19 = mo
  LOAD    ref keluaran = tujuan URAM ;  w16 = register pointer DDR ;  w17 = offset byte
  STORE   ref masukan 0 = sumber URAM ;  w16 = register pointer DDR ;  w17 = offset byte
  END
Register pointer DDR: 0 = keluaran layer 4 (P3 backbone), 1 = keluaran layer 5, 2 = image masukan head (P3/P4/P5
di offset word 0 / 6400 / 9600, sama dengan in_base head tim).

Image DDR (byte): [program][blob CONV 0][blob CONV 1]..., tiap blob rata 64 byte. Blob = urutan yang dibaca
mesin, jadi satu baca DDR berurutan per CONV (beat 128 bit = 16 byte):
  LUT 256 byte (16 beat), lalu untuk tiap ubin keluaran t (16 saluran):
    par 128 byte (8 beat): per saluran 8 byte = bias int32, M u16, SH u8, 0
    bobot padat    : untuk ky,kx: untuk chunk masukan ci (urut segmen): 16 beat, beat j = lajur masukan j,
                     16 byte = saluran keluaran 0..15  (blok [ic][oc] -> beat j langsung ke bank lajur j)
    bobot depthwise: untuk ky,kx: 1 beat = 16 byte bobot saluran 0..15
"""
import numpy as np

OP = dict(CONV=1, ADD=2, MAXPOOL5=3, ATTN=4, LOAD=5, STORE=6, END=15)
IW = 32
LANES = 16
REG_L4, REG_L5, REG_HEAD = 0, 1, 2
HEAD_BASE = dict(p3=0, p4=6400, p5=9600)          # word 128 bit, = in_base head tim


def cw(c):
    return (c + LANES - 1) // LANES


def _al(n, a=64):
    return (n + a - 1) // a * a


class Program:
    pass


def rakit(r):
    """r = NeckInt8.jalan(). Menyisipkan LOAD (tepat sebelum pemakaian pertama) dan STORE (tepat setelah
    keluaran dibuat), mengalokasikan URAM (first-fit berdasarkan umur tensor), mengenkode instruksi + image."""
    ops = [dict(o) for o in r["ops"]]
    shape = {"L4": r["masuk"]["L4"].shape, "L5": r["masuk"]["L5"].shape}
    for o in ops:
        c = o["cout"] if o["op"] == "CONV" else o["c"]
        shape[o["out"]] = (c,) + tuple(o["out_hw"])
    # LOAD / STORE
    seq, dimuat = [], set()
    keluar = dict(zip(r["keluar"], ("p3", "p4", "p5")))
    for o in ops:
        for ref in o["inp"]:
            if ref["t"] in ("L4", "L5") and ref["t"] not in dimuat:
                seq.append(dict(op="LOAD", out=ref["t"], reg=REG_L4 if ref["t"] == "L4" else REG_L5, off=0))
                dimuat.add(ref["t"])
        seq.append(o)
        if o["out"] in keluar:
            nm = keluar[o["out"]]
            seq.append(dict(op="STORE", inp=[dict(t=o["out"], coff=0, c=shape[o["out"]][0], up=False)],
                            reg=REG_HEAD, off=HEAD_BASE[nm] * 16))
    seq.append(dict(op="END"))

    # umur tensor
    def pakai(o):
        return [x["t"] for x in o.get("inp", [])]
    awal, akhir = {}, {}
    for i, o in enumerate(seq):
        if "out" in o:
            awal.setdefault(o["out"], i)
        for t in pakai(o):
            akhir[t] = i
    words = {t: shape[t][1] * shape[t][2] * cw(shape[t][0]) for t in shape}
    # alokasi first-fit: keluaran dialokasikan sebelum masukan op yang sama dibebaskan
    bebas = []            # list (mulai, ukuran) blok terpakai
    base, puncak = {}, 0
    for i, o in enumerate(seq):
        if "out" in o:
            t, n = o["out"], words[o["out"]]
            pos = 0
            for b0, bn in sorted(bebas):
                if pos + n <= b0:
                    break
                pos = max(pos, b0 + bn)
            base[t] = pos
            bebas.append((pos, n))
            puncak = max(puncak, pos + n)
        for t in set(pakai(o)) | ({o["out"]} if "out" in o else set()):
            if akhir.get(t, i) <= i and t in base and (base[t], words[t]) in bebas:
                bebas.remove((base[t], words[t]))

    def ref_w(ref):
        t = ref["t"]
        C, H, W = shape[t]
        assert ref["coff"] % LANES == 0 and ref["c"] % LANES == 0
        return [base[t], cw(C) | (ref["coff"] // LANES) << 8 | (ref["c"] // LANES) << 16 | int(ref["up"]) << 24,
                H << 16 | W]

    # instruksi + blob
    blobs = []
    inst = []
    for o in seq:
        w = [0] * IW
        k, s_, dw = o.get("k", 0), o.get("s", 0), int(o.get("dw", False))
        nseg = len(o.get("inp", []))
        w[0] = OP[o["op"]] | k << 4 | s_ << 8 | dw << 12 | nseg << 16
        if "out" in o:
            w[1:4] = ref_w(dict(t=o["out"], coff=0, c=shape[o["out"]][0], up=False))
        for j, ref in enumerate(o.get("inp", [])):
            w[4 + 3 * j:7 + 3 * j] = ref_w(ref)
        if o["op"] == "CONV":
            cout = o["cout"]
            w[16] = (o["pad"] & 0xFF) | cw(cout) << 8
            bl = bytearray(bytes((np.asarray(o["lut"]) & 0xFF).astype(np.uint8)))
            wq = np.asarray(o["w"])
            for t in range(cw(cout)):
                for oc in range(t * 16, t * 16 + 16):
                    bl += int(o["b"][oc]).to_bytes(4, "little", signed=True)
                    bl += int(o["m"][oc]).to_bytes(2, "little") + bytes([int(o["sh"][oc]), 0])
                for ky in range(k):
                    for kx in range(k):
                        if dw:
                            bl += bytes((wq[t * 16:(t + 1) * 16, 0, ky, kx] & 0xFF).astype(np.uint8))
                        else:
                            for ci in range(cw(wq.shape[1])):
                                blk = wq[t * 16:(t + 1) * 16, ci * 16:(ci + 1) * 16, ky, kx].T     # [ic][oc]
                                bl += bytes((blk & 0xFF).astype(np.uint8).reshape(-1))
            w[18] = len(bl)
            blobs.append((len(inst), bl))
        elif o["op"] == "ADD":
            w[16] = (o["za"] & 0xFF) | (o["zb"] & 0xFF) << 8 | (o["z_out"] & 0xFF) << 16 | o["sh"] << 24
            w[17], w[18] = o["ma"], o["mb"]
        elif o["op"] == "ATTN":
            w[16] = o["nh"] | o["kd"] << 8 | o["hd"] << 16
            w[17] = o["me"]
            w[18] = o["she"] | o["sho"] << 8 | (o["z_out"] & 0xFF) << 16
            w[19] = o["mo"]
        elif o["op"] in ("LOAD", "STORE"):
            w[16], w[17] = o["reg"], o["off"]
        inst.append(w)

    P = Program()
    P.seq, P.shape, P.base, P.words, P.puncak = seq, shape, base, words, puncak
    pos = _al(len(inst) * IW * 4)
    img = bytearray(pos)
    for i, bl in blobs:
        inst[i][17] = pos
        img += bl + bytes(_al(len(bl)) - len(bl))
        pos = len(img)
    for w, o in zip(inst, seq):
        assert all(0 <= v < 2**32 for v in w), (o.get("nama"), w)
    img[0:len(inst) * IW * 4] = np.asarray(inst, dtype=np.uint32).tobytes()
    P.img, P.inst = bytes(img), inst
    P.bagian = dict(program=(0, len(inst) * IW * 4),
                    blob_conv=(_al(len(inst) * IW * 4), sum(len(b) for _, b in blobs)))
    return P


# --------------------------------------------------------------------------- eksekutor acuan
def _baca(mem, w0, w1, w2, H, W):
    """Pandangan ref -> (C, H, W) int64. H, W = ukuran pandangan (2x sumber bila up)."""
    cws, coff, nch, up = w1 & 0xFF, (w1 >> 8) & 0xFF, (w1 >> 16) & 0xFF, (w1 >> 24) & 1
    Hs, Ws = w2 >> 16, w2 & 0xFFFF
    blk = mem[w0:w0 + Hs * Ws * cws].reshape(Hs, Ws, cws, LANES)[:, :, coff:coff + nch].reshape(Hs, Ws, -1)
    t = blk.transpose(2, 0, 1)
    if up:
        t = t.repeat(2, axis=1).repeat(2, axis=2)
    assert t.shape[1:] == (H, W), (t.shape, H, W)
    return t.astype(np.int64)


def _tulis(mem, w0, w1, w2, t):
    cws = w1 & 0xFF
    C, H, W = t.shape
    assert C == cws * LANES and (w2 >> 16) == H and (w2 & 0xFFFF) == W
    mem[w0:w0 + H * W * cws] = t.transpose(1, 2, 0).reshape(H * W * cws, LANES)


def _s8(v):
    v &= 0xFF
    return v - 256 if v >= 128 else v


def eksekusi(img, ddr, puncak, jejak=None, snap=None):
    """img = image DDR (bytes); ddr = {reg: bytearray} (0: L4, 1: L5 dalam format HWC int8, 2: keluaran head).
    jejak: dict opsional, diisi keluaran tiap instruksi (nama urutan) untuk dibandingkan dengan golden.
    snap : dict opsional {pc: None}; diisi salinan memori aktivasi TEPAT SEBELUM instruksi pc (data uji RTL)."""
    from neck_int8 import EXP_LUT, _rshift_round
    mem = np.zeros((puncak, LANES), dtype=np.int64)
    u8 = np.frombuffer(img, dtype=np.uint8)
    pc = 0
    while True:
        w = [int(v) for v in np.frombuffer(img, dtype=np.uint32, count=IW, offset=pc * IW * 4)]
        op, k, s, dw, nseg = w[0] & 0xF, (w[0] >> 4) & 0xF, (w[0] >> 8) & 0xF, (w[0] >> 12) & 1, (w[0] >> 16) & 0xF
        if op == OP["END"]:
            break
        if snap is not None and pc in snap:
            snap[pc] = mem.copy()
        o1, o2, o3 = w[1:4]
        Ho, Wo = o3 >> 16, o3 & 0xFFFF
        refs = [w[4 + 3 * j:7 + 3 * j] for j in range(nseg)]
        if op == OP["LOAD"]:
            cws = o2 & 0xFF
            n = Ho * Wo * cws * LANES
            raw = np.frombuffer(bytes(ddr[w[16]][w[17]:w[17] + n]), dtype=np.int8).astype(np.int64)
            mem[o1:o1 + Ho * Wo * cws] = raw.reshape(-1, LANES)
            y = None
        elif op == OP["STORE"]:
            r0 = refs[0]
            cws, Hs, Ws = r0[1] & 0xFF, r0[2] >> 16, r0[2] & 0xFFFF
            blk = mem[r0[0]:r0[0] + Hs * Ws * cws]
            ddr[w[16]][w[17]:w[17] + blk.size] = (blk & 0xFF).astype(np.uint8).tobytes()
            y = None
        elif op == OP["CONV"]:
            Hi, Wi = Ho * s, Wo * s
            x = np.concatenate([_baca(mem, *r, Hi, Wi) for r in refs])
            cin, cout = x.shape[0], (w[16] >> 8 & 0xFF) * LANES
            pad = _s8(w[16])
            nt = cout // LANES
            nci = 1 if dw else cin // LANES
            per = 128 + k * k * (LANES if dw else nci * 256)          # byte per ubin
            assert w[18] == 256 + nt * per
            lut = u8[w[17]:w[17] + 256].astype(np.int8).astype(np.int64)
            ub = u8[w[17] + 256:w[17] + w[18]].reshape(nt, per)
            pr = ub[:, :128].reshape(cout, 8)
            b = pr[:, 0:4].copy().view(np.int32).reshape(-1).astype(np.int64)
            m = pr[:, 4:6].copy().view(np.uint16).reshape(-1).astype(np.int64)
            sh = pr[:, 6].astype(np.int64)
            raw = ub[:, 128:].astype(np.int8).astype(np.int64)
            if dw:
                wq = raw.reshape(nt, k, k, LANES).transpose(0, 3, 1, 2).reshape(cout, 1, k, k)
            else:   # (t, ky, kx, ci, ic, oc) -> (t, oc, ci, ic, ky, kx)
                wq = raw.reshape(nt, k, k, nci, LANES, LANES).transpose(0, 5, 3, 4, 1, 2).reshape(cout, cin, k, k)
            from neck_int8 import _conv_int
            acc = _conv_int(x, wq, b, k, s, cout if dw else 1, pad)
            pre = np.clip(_rshift_round(acc * m[:, None, None], sh[:, None, None]), -128, 127)
            y = lut[pre + 128]
        elif op == OP["ADD"]:
            a = _baca(mem, *refs[0], Ho, Wo)
            bb = _baca(mem, *refs[1], Ho, Wo)
            za, zb, zo, sh = _s8(w[16]), _s8(w[16] >> 8), _s8(w[16] >> 16), (w[16] >> 24) & 0xFF
            v = (a - za) * w[17] + (bb - zb) * w[18]
            y = np.clip(_rshift_round(v, sh) + zo, -128, 127)
        elif op == OP["MAXPOOL5"]:
            x = _baca(mem, *refs[0], Ho, Wo)
            xp = np.pad(x, ((0, 0), (2, 2), (2, 2)), constant_values=-128)
            y = xp[:, 0:Ho, 0:Wo]
            for dy in range(5):
                for dx in range(5):
                    y = np.maximum(y, xp[:, dy:dy + Ho, dx:dx + Wo])
        elif op == OP["ATTN"]:
            nh, kd, hd = w[16] & 0xFF, (w[16] >> 8) & 0xFF, (w[16] >> 16) & 0xFF
            me, she, sho, zo, mo = w[17], w[18] & 0xFF, (w[18] >> 8) & 0xFF, _s8(w[18] >> 16), w[19]
            N = Ho * Wo
            q, kk, v = (_baca(mem, *r, Ho, Wo).reshape(nh, -1, N) for r in refs)
            S = np.matmul(q.transpose(0, 2, 1), kk)
            d = S - S.max(axis=-1, keepdims=True)
            t = np.clip(_rshift_round(d * me, she), -255, 0)
            e = EXP_LUT[t + 255]
            tot = e.sum(axis=-1, keepdims=True)
            R = ((np.int64(1) << 30) + tot // 2) // tot
            p = np.minimum(_rshift_round(e * R, 15), 32767)
            o_acc = np.matmul(v, p.transpose(0, 2, 1)).reshape(nh * hd, Ho, Wo)
            y = np.clip(_rshift_round(o_acc * mo, sho) + zo, -128, 127)
        else:
            raise ValueError(f"opcode {op} di pc {pc}")
        if y is not None:
            _tulis(mem, o1, o2, o3, y)
            if jejak is not None:
                jejak[pc] = y
        pc += 1
    return mem


def ddr_masukan(l4q, l5q):
    """Keluaran backbone (int8 CHW) -> buffer DDR HWC (sama dengan format DMA backbone)."""
    f = lambda a: bytearray(np.ascontiguousarray(np.asarray(a).transpose(1, 2, 0)).astype(np.int8).tobytes())
    return {REG_L4: f(l4q), REG_L5: f(l5q), REG_HEAD: bytearray(11200 * 16)}


def gambar_head(p3, p4, p5):
    """Format RAM aktivasi masukan head tim (11200 word x 16 byte) dari P3/P4/P5 int8 CHW."""
    out = np.zeros((11200, LANES), dtype=np.int64)
    for a, b0 in ((p3, 0), (p4, 6400), (p5, 9600)):
        C, H, W = a.shape
        out[b0:b0 + H * W * cw(C)] = np.asarray(a).transpose(1, 2, 0).reshape(-1, LANES)
    return (out & 0xFF).astype(np.uint8).tobytes()


def ringkas(P):
    jum = {}
    for o in P.seq:
        jum[o["op"]] = jum.get(o["op"], 0) + 1
    ur = 2 * -(-P.puncak // 4096)
    lines = [f"instruksi {len(P.seq)} {jum}",
             f"puncak memori aktivasi {P.puncak} word x 128 bit = {P.puncak*16/1024:.0f} KB (~{ur} URAM 4Kx72)",
             "image DDR {:.1f} KB: ".format(len(P.img) / 1024) +
             ", ".join(f"{n} {v[1]} B @ {v[0]}" for n, v in P.bagian.items())]
    return "\n".join(lines)


def daftar(P):
    """Listing instruksi yang mudah dibaca."""
    out = []
    for i, o in enumerate(P.seq):
        t = o["op"]
        dst = f" -> {o['out']}@{P.base[o['out']]}" if "out" in o else ""
        src = ", ".join(f"{x['t']}{'[%d:%d]' % (x['coff'], x['coff'] + x['c']) if x['coff'] or x['c'] != P.shape[x['t']][0] else ''}"
                        f"{'^2' if x['up'] else ''}" for x in o.get("inp", []))
        ex = ""
        if t == "CONV":
            ex = f" k{o['k']} s{o['s']}{' dw' if o['dw'] else ''} {o['cin']}->{o['cout']} {tuple(o['out_hw'])}"
        out.append(f"{i:3d} {t:<8} {o.get('nama', ''):<22} ({src}){dst}{ex}")
    return "\n".join(out)
