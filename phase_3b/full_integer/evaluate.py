"""Compare frozen integer inference with three software controls on a fixed image list."""
import time
START = time.monotonic()
import argparse
import hashlib
import os
from pathlib import Path
import tempfile
os.environ.update(YOLO_AUTOINSTALL='false',YOLO_OFFLINE='true',OPENBLAS_NUM_THREADS='1')

import numpy as np
import cv2
import torch

from engine import BB, Engine, read
from frozen_head import D, B, ROOT, GOLD, g
from run import CONFIG, prepare, decode, plot, ranges, save
from verify_original import match, agreement
from sample import DEFAULT, images
from ultra_adapter import UltraHead
from generate import graph
import quantize as q

OUT = D/'evaluation'
CONTROLS = ('fp32','int8','mixed')


class Controls:
    def __init__(self,program):
        model = ROOT/'phase_2a/yolo26n.pt'
        assert hashlib.sha256(model.read_bytes()).hexdigest()==CONFIG['checkpoint']
        self.u = UltraHead(str(model))
        self.p = program
        self.q = read(GOLD/'quantization.json')['stats']
        self.bb = read(BB/'metrics.json')['layers']

    def head(self,features):
        act,box = q.run_int(self.p,self.q,features)
        return np.array(g.post(act,box,self.p,CONFIG['K']),dtype=np.int64)

    @torch.no_grad()
    def run(self,bgr,rgb,data):
        # Same unfused network and official letterbox as Phase 2A.
        np.testing.assert_array_equal(rgb,self.u.letterbox(bgr,160)[0])
        features = []
        def capture(module,args):
            features.extend(t[0].numpy().astype(np.float64) for t in args[0])
        hook = self.u.det.register_forward_pre_hook(capture)
        try:
            x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1))).float()[None]/255
            output = self.u.net(x)
            fp32 = (output[0] if isinstance(output,tuple) else output)[0].numpy()
        finally:
            hook.remove()
        assert fp32.shape==(300,6) and np.isfinite(fp32).all() and len(features)==3
        inputs = {}
        for i in (4,5):
            k = f'L{i}'
            meta = self.bb[k]
            inputs[i] = ((data[k].astype(np.float64)-meta['zero_point'])*meta['scale']).astype(np.float32)
        mixed = graph(self.u.net,inputs)
        return dict(fp32=fp32,int8=self.head(features),
                    mixed=self.head([mixed[i][0].astype(np.float64) for i in (16,19,22)]))


def check_controls(controls,engine):
    bgr,rgb,_ = prepare((ROOT/'assets/gambar_tes.jpeg').read_bytes())
    data,_,_ = engine.infer(rgb)
    rows = controls.run(bgr,rgb,data)
    np.testing.assert_array_equal(rows['fp32'],np.load(GOLD/'predictions.npy'))
    for name,path in [('int8',GOLD/'rows_golden.txt'),('mixed',B/'mixed_inference/head/rows.txt')]:
        np.testing.assert_array_equal(rows[name],np.loadtxt(path,dtype=np.int64))
    print('Control replay passed on all 300/100/100 original rows',flush=True)


def main(root):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    engine = Engine()
    controls = Controls(engine.head)
    check_controls(controls,engine)
    OUT.mkdir(exist_ok=True)
    scores = {name:[] for name in CONTROLS}
    checks,completed = [],[]
    for record,raw in images(root):
        if time.monotonic()-START>=590:
            break
        assert record['sha256']!=CONFIG['image']
        stem = Path(record['file']).stem
        bgr,rgb,geo = prepare(raw)
        data,stats,(_,_,rows) = engine.infer(rgb)
        integer = decode(rows,geo)
        refs = controls.run(bgr,rgb,data)
        comparisons = {}
        for name,pred in refs.items():
            items = decode(pred,geo,integer=name!='fp32')
            comparisons[name] = match(integer,items)
            scores[name].append(comparisons[name])
        plot(OUT/(stem+'.jpg'),bgr,[('FP32',comparisons['fp32']['reference']),('Full integer',integer)])
        save(OUT/(stem+'.json'),dict(**record,geometry=geo,integer=integer,comparisons=comparisons,
                                     **ranges([stats]),operator_checks=stats))
        np.savetxt(OUT/(stem+'.txt'),rows,fmt='%d')
        checks.append(stats)
        completed.append(stem)
        summary = dict(images=completed,confidence_gt=CONFIG['conf'],elapsed_seconds=time.monotonic()-START,
                       agreement={name:agreement(pairs) for name,pairs in scores.items()},**ranges(checks))
        save(OUT/'summary.json',summary)
        print(len(completed),stem,summary['agreement']['fp32']['matched'],'cumulative matches',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--coco',type=Path,default=DEFAULT)
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(YOLO_CONFIG_DIR=tmp,MPLCONFIGDIR=tmp)
        main(parser.parse_args().coco)
