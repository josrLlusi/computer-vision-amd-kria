"""Compare the 16-lane RTL dumps and plot all detections above the Phase 2A threshold."""
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HEAD = HERE / 'head'
GOLD = ROOT / 'phase_2a/golden/160'


def iou(a, b):
    def area(r):
        return np.maximum(0, r[2:] - r[:2]).prod()
    a, b = np.array(a), np.array(b)
    overlap = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return float(overlap / (area(a) + area(b) - overlap))


def compare(mixed, baseline):
    unused = set(range(len(baseline)))
    pairs, added = [], []
    for index, det in enumerate(mixed):
        candidates = [(iou(det['xyxy'], baseline[j]['xyxy']), j)
                      for j in unused if det['id'] == baseline[j]['id']]
        if not candidates or max(candidates)[0] < 0.5:
            added.append(index)
            continue
        overlap, j = max(candidates)
        unused.remove(j)
        pairs.append(dict(mixed_index=index, reference_index=j, iou=overlap,
                          delta_confidence=det['confidence'] - baseline[j]['confidence'],
                          delta_xyxy=(np.array(det['xyxy']) - baseline[j]['xyxy']).tolist()))
    return dict(matches=pairs, missing=sorted(unused), added=added)


def plot(image, groups, conf):
    # Use the same original pixel coordinates and display scale for all panels.
    image = image.convert('RGB')
    w, h = image.size
    gap = 16
    canvas = Image.new('RGB', (3*w + 4*gap, h+154), '#101925')
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.truetype('DejaVuSans-Bold.ttf', 21)
    header = ImageFont.truetype('DejaVuSans-Bold.ttf', 16)
    text = ImageFont.truetype('DejaVuSans.ttf', 15)
    label = ImageFont.truetype('DejaVuSans-Bold.ttf', 13)
    draw.text((gap, 12), 'YOLO26n   /   160 × 160', font=title, fill='white')
    draw.text((canvas.width-gap, 18), f'Confidence > {conf}    •    Original image coordinates',
              font=text, anchor='rt', fill='#bfccdb')
    for panel, (name, items) in enumerate(groups):
        x = gap + panel * (w + gap)
        draw.text((x, 58), name, font=header, fill='white')
        canvas.paste(image, (x, 86))
        for i, item in enumerate(items):
            l, t, r, b = np.rint(item['xyxy']).astype(int)
            color = ['#ffcf54', '#4eeada'][i % 2]
            draw.rectangle((x+l,86+t,x+min(w-1,r),86+min(h-1,b)), outline=color, width=2)
            s = f"{item['name']}  {item['confidence']:.4f}"
            width = int(draw.textlength(s, font=label)) + 14
            left, top = x + min(w-width,l), 86 + max(0,t-23)
            draw.rectangle((left,top,left+width,top+22),fill=color)
            draw.text((left+7,top+10),s,font=label,fill='#101925',anchor='lm')
            draw.text((x,h+96+i*23), f"{item['name']}   ({l}, {t}) – ({r}, {b})", font=text, fill=color)
    canvas.save(HERE / 'detections.png')


def main():
    config = json.loads((GOLD.parent / 'run.json').read_text())
    base = json.loads((GOLD / 'detections.json').read_text())
    image_path = ROOT / 'assets/gambar_tes.jpeg'
    assert hashlib.sha256(image_path.read_bytes()).hexdigest() == config['image']
    geo = base['geometry']
    h, w = geo['shape']
    image = Image.open(image_path)
    assert image.size == (w, h)
    log = (HEAD / 'simulation.log').read_text()
    assert 'PASS' in (HEAD / 'check.log').read_text()
    counts = {}
    for name, n in [('act', 9425), ('box', 2100)]:
        def words(kind):
            data = (HEAD / f'{name}_{kind}.hex').read_text().splitlines()
            return [int(s, 16) for s in data if s.strip() and not s.startswith('//')]
        dump, gold = words('dump'), words('golden')
        assert len(dump) == len(gold) == n
        counts[name] = sum(a != b for a,b in zip(dump, gold))
    rows = np.loadtxt(HEAD / 'rows.txt', dtype=np.int64)
    expected = np.loadtxt(HEAD / 'rows_golden.txt', dtype=np.int64)
    prior = np.loadtxt(GOLD / 'rows_golden.txt', dtype=np.int64)
    assert rows.shape == expected.shape == prior.shape == (100, 6)
    counts['rows'] = int(np.any(rows != expected, axis=1).sum())
    assert not any(counts.values())
    mixed = []
    for i, row in enumerate(rows):
        score = float(row[4]) / 65535
        if score <= config['conf']:
            continue
        label = int(row[5])
        lb = row[:4] / 4
        xy = np.clip((lb - [geo['left'], geo['top']]*2) / geo['r'], 0, [w,h]*2)
        mixed.append(dict(row=i, id=label, name=config['classes'][str(label)], confidence=score,
                          xyxy=xy.tolist(), letterbox_xyxy=lb.tolist()))
    results = dict(confidence_gt=config['conf'], geometry=geo, mixed_rtl=mixed,
                   cycles=int(re.search(r'CYCLES=\s*(\d+)',log)[1]),
                   wall_seconds=float(re.search(r'wall_seconds=([0-9.]+) exit=0', log)[1]),
                   mismatches=counts, changed_ranked_rows_vs_phase2a_int8=int(np.any(rows != prior, axis=1).sum()),
                   changed_by_rank=dict(box=int(np.any(rows[:, :4] != prior[:, :4], axis=1).sum()),
                                        score=int((rows[:, 4] != prior[:, 4]).sum()),
                                        class_id=int((rows[:, 5] != prior[:, 5]).sum())),
                   matching='Descending confidence, same class, highest unused original-image IoU >= 0.5')
    for name in ['fp32','int8']:
        results[name] = dict(reference=base[name], **compare(mixed, base[name]))
    (HERE / 'detections.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    plot(image, [('Phase 2A   /   FP32', base['fp32']), ('Phase 2A   /   INT8 Head', base['int8']),
                 ('Phase 3B.3   /   Mixed RTL + PyTorch', mixed)], config['conf'])


if __name__ == '__main__':
    main()
