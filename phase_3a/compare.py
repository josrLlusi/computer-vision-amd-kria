"""Periksa seluruh hasil simulasi yang sudah tersimpan, tanpa menjalankan ulang RTL."""
from pathlib import Path
import json
import re
import numpy as np

root = Path(__file__).resolve().parents[1]
ref = root/'phase_2a/golden/160'


def read_hex(file, n, width):
    lines = [s.strip() for s in file.read_text().splitlines() if s.strip() and not s.startswith('//')]
    assert len(lines) == n and all(len(s)==2*width for s in lines), file
    return b''.join(bytes.fromhex(s)[::-1] for s in lines)


def weights(d, m):
    # Urutkan kembali per layer: depthwise memakai (chunk, ky, kx, lane).
    lanes = m['L']
    prog = [int(s, 16) for s in (d/'prog.hex').read_text().splitlines()]
    assert prog[:4] == [24,80,5,lanes]
    assert len(prog)==224 and sum(m['scales'],[]) == prog[4:22]
    w = np.frombuffer(read_hex(d/'wgt.hex',m['n_wgt'],lanes),dtype=np.int8)
    end = 0
    result = []
    for i in range(32,224,8):
        src,dst,wi,pi,li,hw,ch,flags = prog[i:i+8]
        k, dw, chunks, cout = flags >> 3, flags & 1, ch >> 16, ch & 65535
        assert wi*lanes == end
        end += k*k*chunks*lanes*(1 if dw else cout)
        v = w[wi*lanes:end]
        if dw:
            v = v.reshape(chunks,k,k,lanes).transpose(0,3,1,2)
        result.append((src*lanes, dst if flags & 4 else dst*lanes, pi, li, hw,
                       chunks*lanes, cout, flags, v.tobytes()))
    assert end==len(w)
    return result


def main():
    base = json.loads((ref/'meta.json').read_text())
    expected = weights(ref, base)
    act = read_hex(ref/'act_golden.hex', 9425, 16)
    box = read_hex(ref/'box_golden.hex', 2100, 2)
    rows = (ref/'rows_golden.txt').read_text().split()
    assert len(rows)==600
    for lane, d in [(16,root/'phase_2b'), (8,root/'phase_3a/L8'), (4,root/'phase_3a/L4')]:
        m = json.loads((d/'meta.json').read_text())
        assert m['L']==lane and m['n_rows']==m['maxdet']==100
        assert weights(d,m)==expected
        for k in ('par','sig','lut'):
            assert (d/(k+'.hex')).read_bytes()==(ref/(k+'.hex')).read_bytes()
        assert read_hex(d/'act_init.hex',m['n_input_words'],lane)==read_hex(ref/'act_init.hex',2800,16)
        for key in ('golden','dump'):
            assert read_hex(d/f'act_{key}.hex',m['act_words'],lane)==act
            assert read_hex(d/f'box_{key}.hex',m['box_words'],2)==box
        for name in ('rows.txt','rows_golden.txt'):
            assert (d/name).read_text().split()==rows
        log = (d/'simulation.log').read_text()
        assert 'Errors: 0, Warnings: 0' in log and 'TIMEOUT' not in log and '$finish' in log
        assert 'ROWS=100' in log and 'exit=0' in log and (d/'check.log').read_text().endswith('PASS\n')
        cycles = int(re.search(r'CYCLES=(\d+)',log)[1])
        runtime = re.search(r'wall_seconds=([\d.]+)',log)[1]
        print(lane, 'PASS', m['act_words'],m['box_words'],m['n_rows'],cycles,runtime)


if __name__ == '__main__':
    main()
