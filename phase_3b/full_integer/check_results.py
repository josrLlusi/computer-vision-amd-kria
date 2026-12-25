"""Recheck saved per-image rows, ranges, pairings and aggregates. Create a linked gallery index."""
from PIL import Image
import numpy as np

from run import CONFIG, decode, ranges
from verify_original import D, read, match, agreement


def main():
    folder = D/'evaluation'
    summary = read(folder/'summary.json')
    sample = read(D/'sample.json')
    names = [r['file'][:-4] for r in sample]
    assert names==summary['images'] and len(set(names))==20
    assert len({r['sha256'] for r in sample})==20 and summary['confidence_gt']==CONFIG['conf']
    scores = {k:[] for k in summary['agreement']}
    stats = []
    lines = ['# COCO val2017 comparisons at 160×160','',
        'Each image links to its FP32 and full integer visualization. The category was used only for selection. '
        'Counts and match statistics use FP32 as the reference. Confidence changes are integer minus FP32. '
        'The JSON links include all three controls, box coordinates and operator checks.','',
        '| Image | Category | FP32 | Integer | Matches | Mean IoU | Mean Δ confidence | Records |',
        '|---|---|---:|---:|---:|---:|---:|---|']
    for name,record in zip(names,sample):
        d = read(folder/(name+'.json'))
        assert all(d[k]==v for k,v in record.items())
        with Image.open(folder/(name+'.jpg')) as img:
            img.verify()
        rows = np.loadtxt(folder/(name+'.txt'),dtype=np.int64)
        assert rows.shape==(100,6) and np.all(np.diff(rows[:,4])<=0)
        det = decode(rows,d['geometry'])
        assert det==d['integer']
        for key,result in d['comparisons'].items():
            assert match(det,result['reference'])==result
            scores[key].append(result)
        stats.append(d['operator_checks'])
        assert all(d[k]==v for k,v in ranges(stats[-1:]).items())
        s = agreement(scores['fp32'][-1:])
        fields = f"{s['mean_iou']:.4f} | {s['mean_delta']:+.4f}" if s['matched'] else '— | —'
        lines.append(f"| [{name}]({name}.jpg) | {record['selection_category']} | {s['reference']} | "
                     f"{s['integer']} | {s['matched']} | {fields} | [JSON]({name}.json) · [rows]({name}.txt) |")
    assert all(summary[k]==v for k,v in ranges(stats).items())
    assert {k:agreement(v) for k,v in scores.items()}==summary['agreement']
    assert not summary['accumulator_overflows']
    (folder/'README.md').write_text('\n'.join(lines)+'\n')
    print('Verified 20 images, 2,000 ranked rows, all saved comparisons and range summaries.')


if __name__=='__main__':
    main()
