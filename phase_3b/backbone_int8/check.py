"""Compare per-frame accepted RTL transactions with the signed CHW golden tensors."""
import json
from pathlib import Path
import re

import numpy as np

HERE = Path(__file__).resolve().parent
RTL = HERE / 'rtl_results'
VECTORS = HERE / 'vectors'
FRAMES = 2


def parse_words(path, width, with_last):
    # %h prints MSB first. Channel 0 occupies the low byte on each interface.
    payload = bytearray()
    last = []
    for line in path.read_text().splitlines():
        word, *flags = line.split()
        if len(word) != width * 2 or len(flags) != int(with_last):
            raise ValueError(f'Invalid transaction: {line!r}')
        payload.extend(bytes.fromhex(word)[::-1])
        if with_last:
            last.append(int(flags[0], 2))
    return np.frombuffer(payload, dtype=np.int8), np.array(last)


def compare(key, expected, width, with_last=False):
    data, last = parse_words(RTL / f'{key}.txt', width, with_last)
    words = expected.size // width
    if data.size != FRAMES * expected.size:
        raise ValueError(f'{key}: received {data.size} bytes, expected {FRAMES * expected.size}')
    actual = data.reshape(FRAMES, words, width)
    diff = actual.astype(np.int16) - expected.reshape(1, words, width)
    row = dict(transfers_per_frame=words, bytes_per_transfer=width,
               byte_mismatches=np.count_nonzero(diff, axis=(1, 2)).tolist(),
               transfer_mismatches=np.count_nonzero(np.any(diff, axis=2), axis=1).tolist(),
               max_abs_lsb=int(np.max(np.abs(diff))))
    if with_last:
        flags = last.reshape(FRAMES, words)
        want = np.zeros_like(flags)
        want[:, -1] = 1
        row.update(tlast_mismatches=np.count_nonzero(flags != want, axis=1).tolist(),
                   tlast_indices_zero_based=[np.flatnonzero(f).tolist() for f in flags])
    return row


def main():
    log = (RTL / 'simulation.log').read_text()
    cycles = int(re.search(r'Siklus clock\s*:\s*(\d+)', log)[1])
    seconds = float(re.search(r'wall_seconds=([0-9.]+) exit=0', log)[1])
    rgb = np.load(HERE.parent / 'reference/input_rgb.npy')
    x = np.rint(rgb.astype(float) * 127 / 255).astype(np.int8)
    padded = np.pad(x, ((0, 0), (0, 0), (0, 1)))
    checks = {'input': compare('input', padded, 4)}
    for i in range(6):
        key = f'L{i}'
        hwc = np.load(VECTORS / f'{key}.npy').transpose(1, 2, 0)
        checks[key] = compare(key, hwc, hwc.shape[2])
        if i in (4, 5):
            name = 'i8_gold.hex' if i == 4 else 'i8_gold2.hex'
            assert bytes.fromhex((VECTORS / name).read_text()) == hwc.tobytes()
            checks['axis_' + key] = compare('axis_' + key, hwc, 4, True)
    passed = ('STATUS: LULUS' in log and 'Errors: 0, Warnings: 0' in log and
              all(not any(c['byte_mismatches'] + c.get('tlast_mismatches', [])) for c in checks.values()))
    report = dict(passed=passed, frames=FRAMES, cycles=cycles, wall_seconds=seconds, checks=checks)
    (RTL / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n')
    print(report)
    if not passed:
        raise SystemExit('RTL mismatch or simulator error')


if __name__ == '__main__':
    main()
