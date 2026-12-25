"""Reconcile simulation counters with geometry and check the exported descriptor limits."""
import csv
import json
from math import prod
from pathlib import Path
import re

B = Path(__file__).resolve().parents[2]/'phase_3b'
D = B/'shared_engine'


def geometry():
    result = []
    def check(name,x,w,s,groups):
        ci,h,width = x
        co,c,k,kw = w
        assert k==kw and k in (1,3) and s in (1,2)
        assert (groups==1 and c==ci) or (groups==ci==co and c==1)
        row = width*((ci+7)//8)
        block = k*k*(1 if groups>1 else 8*((ci+7)//8))
        assert 0<row<=896 and 0<block<=4608 and 0<h<=256 and 0<width<=256
        assert 0<ci<=512 and 0<co<=512
        result.append(dict(name=name,input_chw=x,weights_oihw=w,stride=s,groups=groups,
                           row_words=row,filter_block_words=block))
    bb = json.loads((B/'backbone_int8/metrics.json').read_text())
    for name,meta in bb['convolutions'].items():
        w = meta['weight_shape']
        h,width = bb['layers'][name[:2]]['shape_chw'][1:]
        s = 2 if name.count('.')==1 else 1
        check(name,[w[1],h*s,width*s],w,s,1)
    for folder in ('integer_l6_l9','integer_l10','integer_neck'):
        nodes = {n['name']:n for n in json.loads((B/folder/'plan.json').read_text())['nodes']}
        for n in nodes.values():
            if n['op']=='conv':
                src = nodes[n['inputs'][0]]
                check(('L10.' if folder=='integer_l10' else '')+n['name'],
                      src.get('shape',src.get('shape_chw')),n['weights_oihw'],n['stride'],n.get('groups',1))
    assert len(result)==78
    (D/'geometry.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    vectors = json.loads((D/'vectors.json').read_text())
    log = (D/'simulation.log').read_text()
    assert all(x in log for x in ('RESET_PASS','FAULT_PASS','Errors: 0, Warnings: 0',
                                  f'ALL_PASS {len(vectors)} cases'))
    with (D/'runs.csv').open() as file:
        rows = [{k:int(v) if k!='name' else v for k,v in r.items()} for r in csv.DictReader(file)]
    assert len(rows)==len(vectors)==21
    for idx,(v,r) in enumerate(zip(vectors,rows)):
        assert idx==v['id']==r['id'] and v['name']==r['name']
        assert r['acc_checks']==r['pre_checks']==r['output_bytes']==prod(v['output_chw'])
        assert r['reads']==sum(v['read_words'].values()) and r['writes']==v['write_words']
        assert r['cycles']==v['ideal_cycles']+r['read_stalls']+r['write_stalls']+r['response_waits']
        assert r['mismatches']==0
        assert f"CASE_PASS {r['name']} cycles={r['cycles']} reads={r['reads']} writes={r['writes']}" in log
    def totals(indices):
        return dict(cases=len(indices),**{k:sum(rows[i][k] for i in indices) for k in rows[0]
                    if k not in ('id','name')})
    configs = geometry()
    summary = dict(all_cases=totals(range(len(rows))),
                   pretrained=totals([i for i,v in enumerate(vectors) if v['source']]),
                   sim_seconds=float(re.search(r'wall_seconds=([0-9.]+) exit=0',log)[1]),
                   clip_low=sum(v['clip_low'] for v in vectors),clip_high=sum(v['clip_high'] for v in vectors),
                   geometry_checked=len(configs),max_row_words=max(n['row_words'] for n in configs),
                   max_filter_block_words=max(n['filter_block_words'] for n in configs))
    text = json.dumps(summary,indent=2)
    (D/'summary.json').write_text(text+'\n')
    print(text)


if __name__=='__main__':
    main()
