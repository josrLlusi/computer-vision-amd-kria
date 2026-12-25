"""Phase 3B.2 fixture: freeze Jose's 160px ranges and export RTL parameters."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REF = HERE.parent / 'reference'
MODEL = ROOT / 'phase_2a/yolo26n.pt'
PNG = REF / 'input_rgb.png'
sys.path.insert(0, str(ROOT / 'scripts/int8'))
os.environ.update(YOLO_AUTOINSTALL='false', YOLO_OFFLINE='true', OPENBLAS_NUM_THREADS='1')

import numpy as np
from PIL import Image
import torch
import ekstrak_uji_int8 as jose


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clips(values):
    return dict(low=int((values < -128).sum()), high=int((values > 127).sum()), total=values.size)


def measure_conv(x, p):
    """Replay Jose's arithmetic before each clamp to count real saturation events."""
    w, bias = p['w_q'], p['b_q']
    # Per-channel bound covers every partial sum, including the corrected bias.
    bound = np.abs(bias) + 128 * np.abs(w).sum(axis=(1, 2, 3))
    assert bound.max() < 2**31 and np.abs(w).max() <= 127
    assert p['sh'].min() >= 1 and p['sh'].max() <= 48
    assert (bound * p['m'] + (1 << (p['sh'] - 1))).max() < 2**48
    acc = jose.conv_int(x, w, bias, p['k'], p['s'], p['zi'])
    sh = p['sh'][:, None, None]
    raw = (acc * p['m'][:, None, None] + (1 << (sh - 1))) >> sh
    pre = np.clip(raw, -128, 127)
    lut_raw = np.rint(jose.silu((pre - p['zp']) * p['s_mid']) / p['s_out']) + p['zo']
    y = p['lut'][pre + 128]
    np.testing.assert_array_equal(y, np.clip(lut_raw, -128, 127))
    info = {k: p[k] for k in ('s_in', 'zi', 's_mid', 'zp', 's_out', 'zo')}
    info.update(weight_shape=w.shape, accumulator_bound=int(bound.max()),
                accumulator_observed=[int(acc.min()), int(acc.max())],
                shift_range=[int(p['sh'].min()), int(p['sh'].max())],
                pre_clips=clips(raw), lut_clips=clips(lut_raw))
    return y, info


def measure(result):
    stats = dict(checkpoint_sha256=digest(MODEL), input_png_sha256=digest(PNG),
                 exporter_sha256=digest(Path(jose.__file__)), input_scale=1/127, input_zero_point=0,
                 calibration=dict(images=['input_rgb.png'], percentile=jose.AMAX_PCT,
                                  pre_lo=jose.PRE_LO, asymmetric=jose.ASYM_OUT),
                 layers={}, convolutions={}, residual_clips={})
    convs = stats['convolutions']
    files = result['files']

    def conv(x, name):
        y, convs[name] = measure_conv(x, files[name])
        return y

    y = result['x_q']
    for i in range(6):
        key = f'L{i}'
        prefix = key + 'i8.'
        if i in (2, 4):
            a = conv(y, prefix + 'cv1.')
            branch = a[len(a)//2:]
            t = conv(branch, prefix + 'm0.cv1.')
            u = conv(t, prefix + 'm0.cv2.')
            z = branch + u - files[prefix + 'cv1.']['zo']
            stats['residual_clips'][key] = clips(z)
            y = np.concatenate((a, np.clip(z, -128, 127)))
            prefix += 'cv2.'
        y = conv(y, prefix)
        p = files[prefix]
        ref = np.load(REF / (key + '.npy')).astype(np.float64)
        assert y.shape == ref.shape and np.isfinite(ref).all()
        float_delta = float(np.abs(p['out_f'] - ref).max())
        assert float_delta < 1e-4, (key, float_delta)
        if i in (4, 5):
            np.testing.assert_array_equal(y, result['p3' if i == 4 else 'l5'][0])
        np.save(key + '.npy', y.astype(np.int8))
        err = (y - p['zo']) * p['s_out'] - ref
        idx = np.unravel_index(np.abs(err).argmax(), ref.shape)
        peak = dict(chw=[int(j) for j in idx], fp32=ref[idx], q=int(y[idx]),
                    dequantized=ref[idx] + err[idx])
        # Isolate propagation from the preceding quantized layer for stride-2 convolutions.
        if i in (1, 3, 5):
            prev = np.load(REF / f'L{i-1}.npy').astype(np.float64)
            local_x = np.clip(np.rint(prev / p['s_in']) + p['zi'], -128, 127).astype(np.int64)
            local_y = jose.run(local_x, p)
            peak['dequantized_with_requantized_fp32_input'] = (local_y[idx] - p['zo']) * p['s_out']
        layer = dict(shape_chw=y.shape, scale=p['s_out'], zero_point=p['zo'],
                     relative_l2=np.linalg.norm(err) / np.linalg.norm(ref),
                     mae=np.abs(err).mean(), rmse=np.sqrt(np.mean(err**2)),
                     max_abs=np.abs(err).max(), float_replay_max_abs=float_delta,
                     at_minus128=int((y == -128).sum()), at_plus127=int((y == 127).sum()),
                     final_conv=prefix, peak_error=peak)
        stats['layers'][key] = layer
        print(key, layer)
    assert len(convs) == len(files) == 12
    assert sum(p['w_q'].size for p in files.values()) == 221360
    (HERE / 'metrics.json').write_text(json.dumps(stats, indent=2, allow_nan=False) + '\n')


def main():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    meta = json.loads((REF / 'manifest.json').read_text())
    assert digest(MODEL) == meta['sources_sha256']['phase_2a/yolo26n.pt']
    for line in (REF / 'SHA256SUMS').read_text().splitlines():
        checksum, name = line.split()
        if name.startswith('input') or name in {f'L{i}.npy' for i in range(6)}:
            assert digest(REF / name) == checksum, name
    rgb = np.asarray(Image.open(PNG).convert('RGB').resize((160, 160)))
    np.testing.assert_array_equal(rgb, np.load(REF / 'input_rgb.npy'), strict=True)
    x = np.load(REF / 'input_fp32.npy')
    np.testing.assert_array_equal(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255, x, strict=True)
    jose.AMAX_PCT = 99.99
    ranges = jose.rekam_kalibrasi(str(MODEL), [str(PNG)], 160)
    out = HERE / 'vectors'
    out.mkdir(exist_ok=True)
    os.chdir(out)
    np.save('calibration.npy', ranges)
    jose.pakai_kalibrasi(np.load('calibration.npy').tolist())
    result = jose.chain_build(str(MODEL), str(PNG), 160)
    jose.pakai_kalibrasi(None)
    np.testing.assert_array_equal(result['x_q'], np.rint(x[0] * 127))
    jose.write_hex(jose.hwc(result['x_q']), 'i8_input.hex', 2)
    for stem, p in result['files'].items():
        jose.write_params(p, stem, quiet=True)
    for name, file in [('p3', 'i8_gold.hex'), ('l5', 'i8_gold2.hex')]:
        jose.write_hex(jose.hwc(result[name][0]), file, 2)
    jose.write_cfg(dict(MODE=2, IN_W=160, IN_H=160, IN_CH=3,
                        OUT_W=20, OUT_H=20, OUT_CH=128, O2_W=10, O2_H=10, O2_CH=128,
                        K=1, S=1, PIC=1, POC=1, C=1, CB=1, P1I=1, P1O=1, PM1I=1,
                        PM1O=1, PM2I=1, PM2O=1, P2I=1, P2O=1, PREFIX='L2i8'))
    measure(result)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(YOLO_CONFIG_DIR=tmp, MPLCONFIGDIR=tmp)
        main()
