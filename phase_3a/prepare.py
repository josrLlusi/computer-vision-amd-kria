"""Regenerasi program dan golden dari tensor dan kalibrasi 160 Fase 2A."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/'py'))
import golden as g
import quantize as q
from ultra_adapter import UltraHead

ref = root/'phase_2a/golden/160'
ckpt = root/'phase_2a/yolo26n.pt'


def unpack(path):
    return b''.join(bytes.fromhex(line)[::-1] for line in path.read_text().splitlines()
                    if line.strip() and not line.startswith('//'))


def generate(dest):
    assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == json.loads(
        (ref.parent/'run.json').read_text())['checkpoint']
    model = UltraHead(str(ckpt))
    stats = json.loads((ref/'quantization.json').read_text())['stats']
    feats = [np.load(ref/f'P{i}_fp32.npy').astype(np.float64) for i in (3,4,5)]
    for lanes in (8,4):
        d = dest/f'L{lanes}'
        d.mkdir(parents=True, exist_ok=False)
        p = q.build_program(model.head, stats, feats, model.nc, FB=5, lanes=lanes)
        act, box = g.golden_layers(p)
        rows = g.post(act, box, p, 100)
        meta = g.write_files(p, str(d), rows, act, box)
        meta.update(maxdet=100, n_rows=len(rows), in_base=p.in_base)
        (d/'meta.json').write_text(json.dumps(meta, indent=2)+'\n')
        for name in ('par.hex','lut.hex','sig.hex','box_golden.hex','rows_golden.txt'):
            assert (d/name).read_bytes() == (ref/name).read_bytes(), name
        for name in ('act_init.hex','act_golden.hex'):
            assert unpack(d/name) == unpack(ref/name), name
        print(lanes, meta)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(YOLO_CONFIG_DIR=tmp, MPLCONFIGDIR=tmp, YOLO_AUTOINSTALL='false',
                          YOLO_OFFLINE='true')
        generate(Path(sys.argv[1]))
