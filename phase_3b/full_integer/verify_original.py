"""Verify original-image replay against saved stage tensors, RAM dumps and baselines."""
import hashlib
import re
import sys
import numpy as np

from frozen_head import D, B, ROOT, GOLD, NECK, PORTS, g
from engine import BB, STAGES, Engine, read
from run import CONFIG, prepare, decode, plot, ranges, save

sys.path.insert(0,str(B/'mixed_inference'))
from compare import compare

HEAD = D/'head'


def match(integer,reference):
    result = compare(integer,reference)
    for pair in result['matches']:
        pair['integer_index'] = pair.pop('mixed_index')
    return dict(reference=reference,**result)


def agreement(results):
    pairs = [p for r in results for p in r['matches']]
    ious = [p['iou'] for p in pairs]
    delta = [p['delta_confidence'] for p in pairs]
    missed = sum(len(r['missing']) for r in results)
    extra = sum(len(r['added']) for r in results)
    return dict(images=len(results),reference=len(pairs)+missed,integer=len(pairs)+extra,
                matched=len(pairs),missing=missed,added=extra,
                fully_matched_images=sum(not r['missing'] and not r['added'] for r in results),
                both_empty=sum(not r['reference'] and not r['added'] for r in results),
                mean_iou=float(np.mean(ious)) if pairs else None,min_iou=min(ious,default=None),
                mean_delta=float(np.mean(delta)) if pairs else None,
                mean_abs_delta=float(np.mean(np.abs(delta))) if pairs else None,
                max_abs_delta=max(map(abs,delta),default=None))


def check_layers(rgb,data):
    np.testing.assert_array_equal(rgb,np.load(B/'reference/input_rgb.npy'))
    checks = {}
    for i,name in enumerate([f'L{j}' for j in range(23)]+list(PORTS)):
        folder = BB/'vectors' if i<6 else STAGES[0 if i<10 else 1 if i==10 else 2]/'golden'
        ref = np.load(folder/f'{name}.npy')
        assert ref.dtype==data[name].dtype and ref.shape==data[name].shape
        checks[name] = dict(shape=list(ref.shape),elements=ref.size,
                            mismatches=int(np.count_nonzero(ref!=data[name])))
        assert checks[name]['mismatches']==0, name
    for i in (4,5):
        name = f'L{i}'
        lines = (BB/'rtl_results'/f'axis_{name}.txt').read_text().splitlines()
        words,last = zip(*(line.split() for line in lines))
        hwc = data[name].transpose(1,2,0)
        assert b''.join(bytes.fromhex(w)[::-1] for w in words)==hwc.tobytes()*2
        assert [j for j,value in enumerate(last) if int(value)]==[len(words)//2-1,len(words)-1]
        checks[name]['axis_frames_checked'] = 2
    return checks


def check_head(p,act,box,rows):
    def compare_words(file,expected):
        lines = (HEAD/file).read_text().splitlines()
        found = [int(s,16) for s in lines if s.strip() and not s.startswith('//')]
        assert len(found)==len(expected)
        return sum(int(a!=b) for a,b in zip(found,expected))

    assert (HEAD/'act_init.hex').read_bytes()==(NECK/'act_init.hex').read_bytes()
    assert compare_words('act_init.hex',[g.pack_word(a) for a in p.act_init[:p.n_input_words]])==0
    counts = {}
    for ram,values,bits in [('act',[g.pack_word(a) for a in act],128),('box',box,16)]:
        expected = [int(v) & ((1<<bits)-1) for v in values]
        assert compare_words(ram+'_golden.hex',expected)==0
        counts[ram] = compare_words(ram+'_dump.hex',expected)
    actual = np.loadtxt(HEAD/'rows.txt',dtype=np.int64)
    assert actual.shape==rows.shape==(100,6)
    np.testing.assert_array_equal(rows,np.loadtxt(HEAD/'rows_golden.txt',dtype=np.int64))
    counts['rows'] = int(np.any(actual!=rows,axis=1).sum())
    assert not any(counts.values()) and 'PASS' in (HEAD/'check.log').read_text()
    log = (HEAD/'simulation.log').read_text()
    return actual,dict(mismatches=counts,words=dict(act=len(act),box=len(box),rows=len(rows)),
                       cycles=int(re.search(r'CYCLES=\s*(\d+)',log)[1]),
                       seconds=float(re.search(r'wall_seconds=([0-9.]+) exit=0',log)[1]))


def main():
    image = (ROOT/'assets/gambar_tes.jpeg').read_bytes()
    assert hashlib.sha256(image).hexdigest()==CONFIG['image']
    bgr,rgb,geo = prepare(image)
    pipeline = Engine()
    data,stats,outputs = pipeline.infer(rgb)
    checks = check_layers(rgb,data)
    rows,rtl = check_head(pipeline.head,*outputs)
    integer = decode(rows,geo)
    baseline = read(GOLD/'detections.json')
    mixed = read(B/'mixed_inference/detections.json')
    assert geo==baseline['geometry']==mixed['geometry']
    references = dict(fp32=baseline['fp32'],int8=baseline['int8'],mixed=mixed['mixed_rtl'])
    details = {name:match(integer,items) for name,items in references.items()}
    results = {name:agreement([pairs]) for name,pairs in details.items()}
    save(D/'original.json',dict(sha256=CONFIG['image'],geometry=geo,confidence_gt=CONFIG['conf'],
         integer=integer,comparisons=details,summary=results,rtl=rtl,layers=checks,**ranges([stats])))
    save(D/'original_ranges.json',stats)
    plot(D/'original.png',bgr,[('Phase 2A FP32',references['fp32']),('Phase 2A INT8 Head',references['int8']),
                               ('Phase 3B.3 mixed',references['mixed']),('Full integer + Head RTL',integer)])
    print(rtl,results)


if __name__=='__main__':
    main()
