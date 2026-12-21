"""Anotasi dari baris RTL saja, dengan geometri letterbox Fase 2A."""
import json
from pathlib import Path
import cv2
import numpy as np

here = Path(__file__).resolve().parent
root = here.parent
ref = root/'phase_2a/golden'
geo = json.loads((ref/'160/detections.json').read_text())['geometry']
config = json.loads((ref/'run.json').read_text())
image = cv2.imread(str(root/'assets/gambar_tes.jpeg'))
height, width = image.shape[:2]
assert [height, width] == geo['shape']
rows = np.loadtxt(here/'rows.txt', dtype=np.int64)
assert rows.shape == (100, 6)
out = []
for row in rows:
    conf = float(row[4]) / 65535
    if conf <= config['conf']:
        continue
    xy = (row[:4]/4 - [geo['left'], geo['top']]*2) / geo['r']
    xy = np.clip(xy, 0, [width, height]*2)
    name = config['classes'][str(row[5])]
    out.append(dict(id=int(row[5]), name=name, confidence=conf, xyxy=xy.tolist()))
    x, y, r, b = np.rint(xy).astype(int)
    label = f'{name} {conf:.3f}'
    font = cv2.FONT_HERSHEY_SIMPLEX
    tw, th = cv2.getTextSize(label, font, .5, 1)[0]
    tx = min(x, width-tw-10)
    ty = max(y, th+10)
    col = (53, 235, 255)
    cv2.rectangle(image, (x,y), (r,b), col, 2)
    cv2.rectangle(image, (tx,ty-th-10), (tx+tw+9, ty), col, -1)
    cv2.putText(image, label, (tx+4,ty-5), font, .5, (24,25,32), 1, cv2.LINE_AA)
(here/'detections.json').write_text(json.dumps(out, indent=2)+'\n')
assert cv2.imwrite(str(here/'rtl_160.png'), image)
