"""Run frozen 160x160 integer YOLO26n on a local image. No checkpoint required."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from engine import Engine, GOLD, read

CONFIG = read(GOLD.parent/'run.json')


def save(path, obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def prepare(raw):
    bgr = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('Could not decode image')
    h,w = bgr.shape[:2]
    r = min(160/h,160/w)
    nw,nh = max(1,round(w*r)),max(1,round(h*r))
    left,top = (160-nw)//2,(160-nh)//2
    rgb = np.full((160,160,3),114,dtype=np.uint8)
    rgb[top:top+nh,left:left+nw] = cv2.resize(bgr,(nw,nh),interpolation=cv2.INTER_LINEAR)[:,:,::-1]
    return bgr,rgb,dict(shape=[h,w],r=r,left=left,top=top)


def decode(rows,geo,integer=True):
    h,w = geo['shape']
    items = []
    for index,row in enumerate(rows):
        score = float(row[4])/(65535 if integer else 1)
        if score <= CONFIG['conf']:
            continue
        label = int(row[5])
        lb = row[:4].astype(float)/(4 if integer else 1)
        xy = np.clip((lb-[geo['left'],geo['top']]*2)/geo['r'],0,[w,h]*2)
        items.append(dict(row=index,id=label,name=CONFIG['classes'][str(label)],confidence=score,
                          xyxy=xy.tolist(),letterbox_xyxy=lb.tolist()))
    return items


def plot(path,bgr,groups):
    image = Image.fromarray(bgr[:,:,::-1])
    factor = min(640/image.width,640/image.height)
    w,h = [max(1,round(x*factor)) for x in image.size]
    image = image.resize((w,h),Image.Resampling.LANCZOS)
    col = min(2,len(groups))
    width = max(320,w)
    canvas = Image.new('RGB',((width+12)*col+12,(h+62)*((len(groups)+col-1)//col)+12),'#111b29')
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.truetype('DejaVuSans-Bold.ttf',17)
    font = ImageFont.truetype('DejaVuSans-Bold.ttf',13)
    for i,(label,items) in enumerate(groups):
        x,y = 12+(i%col)*(width+12),62+(i//col)*(h+62)
        draw.text((x,y-36),label+'  ·  '+str(len(items)),fill='white',font=title)
        panel = image.copy()
        d = ImageDraw.Draw(panel)
        occupied = []
        for j,item in enumerate(items):
            a,b,c,e = [round(v*factor) for v in item['xyxy']]
            color = ('#40ffbd','#ffcf51','#82b4ff','#ff99c4')[j%4]
            d.rectangle((min(a,c,w-1),min(b,e,h-1),min(w-1,max(a,c)),min(h-1,max(b,e))),outline=color,width=3)
            s = f"{item['name']} {item['confidence']:.3f}"
            length = int(d.textlength(s,font=font))+10
            left = max(0,min(a,w-length))
            top = max(0,min(b-21,h-21))
            for t in [top]+list(range(b,max(b,h-19),21))+list(range(top-21,-1,-21)):
                if not any(l<left+length and r>left and abs(v-t)<20 for l,r,v in occupied):
                    top=t
                    break
            occupied.append((left,left+length,top))
            d.rectangle((left,top,left+length,top+19),fill=color)
            d.text((left+5,top+9),s,font=font,anchor='lm',fill='#101925')
        canvas.paste(panel,(x,y))
    canvas.save(path,quality=91)


def ranges(records):
    clips = {}
    maxima = {}
    overflows = 0
    for stats in records:
        for name,info in stats.items():
            stage = 'head' if name.startswith('head.') else 'L0-L22'
            if 'acc_min' in info:
                overflows += int(info['acc_min'] < -2**31 or info['acc_max'] >= 2**31)
            if 'qk_peak' in info:
                overflows += int(info['qk_peak'] >= 2**31) + int(info['av_peak'] >= 2**31)
            for key,c in info.items():
                if key.endswith('_clips'):
                    sums = clips.setdefault(stage+'.'+key,dict(low=0,high=0,total=0))
                    for k in sums:
                        sums[k] += c[k]
                elif key in ('acc_min','acc_max','acc_bound','rounded_product_bound','bias_sum_bound',
                             'sum_bound','dot_bound','av_bound','qk_peak','av_peak'):
                    k = stage+'.'+('abs_acc' if key in ('acc_min','acc_max') else key)
                    maxima[k] = max(maxima.get(k,0),abs(c))
    # All convolution, attention and addition bounds are asserted before returning.
    return dict(clipping=clips,maxima=maxima,accumulator_overflows=overflows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image',type=Path)
    parser.add_argument('--out',type=Path,required=True,help='New directory for detections and diagnostics')
    args = parser.parse_args()
    raw = args.image.read_bytes()
    bgr,rgb,geo = prepare(raw)
    _,stats,(_,_,rows) = Engine().infer(rgb)
    det = decode(rows,geo)
    args.out.mkdir(parents=True,exist_ok=False)
    np.savetxt(args.out/'rows.txt',rows,fmt='%d')
    save(args.out/'detections.json',dict(sha256=hashlib.sha256(raw).hexdigest(),geometry=geo,
         confidence_gt=CONFIG['conf'],detections=det,**ranges([stats])))
    plot(args.out/'detections.jpg',bgr,[('Integer YOLO26n',det)])
    print(json.dumps(det,indent=2))


if __name__=='__main__':
    main()
