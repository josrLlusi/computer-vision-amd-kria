"""Reusable integer spatial attention. Inputs are CHW packed QKV projections."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'integer_l6_l9'))
from integer import counts, rounded, sat


def softmax(scores, lut, bits):
    """Normalize over keys in raster order, carrying the remainder between keys."""
    unit = 1 << bits
    assert scores.dtype == np.int16 and lut.dtype == np.int64
    assert 1 <= bits <= 15 and lut[0] == unit and lut[-1] == 0
    assert (np.diff(lut) <= 0).all() and len(lut) <= 65536
    assert unit*unit + scores.shape[-1]*unit - 1 < 2**32
    peak = scores.max(axis=-1, keepdims=True)
    distance = peak.astype(np.int64) - scores
    index = np.minimum(distance, len(lut)-1)
    weights = lut[index]
    denom = weights.sum(axis=-1, keepdims=True)
    assert unit <= denom.min() and unit*unit + int(denom.max()) - 1 < 2**32
    carry = denom[...,0] >> 1
    remainder = np.empty_like(weights)
    prob = np.empty_like(weights)
    for i in range(weights.shape[-1]):
        numerator = (weights[...,i] << bits) + carry
        prob[...,i], carry = np.divmod(numerator, denom[...,0])
        remainder[...,i] = carry
    assert (carry == (denom[...,0] >> 1)).all()
    assert (prob.sum(axis=-1) == unit).all() and 0 <= prob.min() <= prob.max() <= unit
    return dict(row_max=peak, distance=distance.astype(np.uint16), index=index.astype(np.uint16),
                exp=weights.astype(np.uint16), denom=denom.astype(np.uint32),
                remainder=remainder.astype(np.uint32), prob=prob.astype(np.uint16))


def scale(x, factor, bound):
    m, = factor['m']
    shift = factor['shift']
    assert 1 <= m <= 65535 and 1 <= shift <= 40
    assert np.abs(x).max() <= bound < 2**31
    assert bound*m + (1 << (shift-1)) < 2**48
    result = rounded(x*m, shift)
    assert -(1 << 31) <= result.min() <= result.max() < (1 << 31)
    return result


def spatial(qkv, zero, av_zero, cfg, lut):
    """Return QKV taps, weighted values and the unweighted V map for depthwise PE."""
    heads, dk, dv = cfg['heads'], cfg['key_dim'], cfg['value_dim']
    assert -128 <= zero <= 127 and -128 <= av_zero <= 127
    assert len(lut) == cfg['exp_limit']+1
    channels, height, width = qkv.shape
    assert channels == heads * (2*dk + dv) and qkv.dtype == np.int8
    packed = qkv.reshape(heads, 2*dk+dv, height*width)
    q, k, v = np.split(packed, [dk, 2*dk], axis=1)
    centered_q, centered_k, centered_v = (a.astype(np.int64)-zero for a in (q,k,v))
    radius = max(128+zero,127-zero)
    dot = centered_q.transpose(0,2,1) @ centered_k
    raw = scale(dot, cfg['score_factor'], dk*radius*radius)
    scores = raw.clip(-32768,32767).astype(np.int16)
    values = dict(heads=packed, q=q, k=k, v=v, qk=dot.astype(np.int32),
                  scores_raw=raw.astype(np.int32), scores=scores)
    bits = cfg['probability_bits_fraction']
    values.update(softmax(scores, lut, bits))
    weighted = centered_v @ values['prob'].astype(np.int64).transpose(0,2,1)
    # Probability normalization makes this a convex combination multiplied by 2^bits.
    av = scale(weighted, cfg['av_factor'], radius << bits) + av_zero
    assert -(1 << 31) <= av.min() <= av.max() < (1 << 31)
    shape = (heads*dv, height, width)
    values.update(av_heads=weighted.astype(np.int32), av_raw=av.reshape(shape).astype(np.int32),
                  av=sat(av).reshape(shape), v_map=v.reshape(shape))
    info = dict(dot_bound=dk*radius*radius, av_bound=radius << bits,
                score_clips=int(np.count_nonzero(raw != scores)),
                lut_index_clamps=int(np.count_nonzero(values['distance'] > len(lut)-1)),
                exp_zero=int(np.count_nonzero(values['exp']==0)), av_clips=counts(av),
                rows=int(scores.shape[0]*scores.shape[1]), probability_sum=1 << bits)
    return values, info
