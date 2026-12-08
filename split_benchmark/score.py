"""Freeze a validation-only blend, then evaluate official weighted Pearson on one test."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data import CACHE, ROOT, info, labels

RESULT = ROOT/'result'
NAMES = ('GABA','TCN','GABA + TCN')
# Additive moments permit exact pooling over heterogeneous asset availability and time blocks.
def moment_cube(segment):
    meta=info()
    lo,hi=meta['bounds'][segment]
    ts=np.load(CACHE/'timestamps.npy',mmap_mode='r')[lo:hi]
    dates,day=np.unique(ts//86400,return_inverse=True)
    y=labels(segment)
    weights=meta['weights']
    cube=np.zeros((len(dates),14,10),np.float64)
    counts=np.zeros((len(dates),14),np.int64)
    for c,weight in enumerate(weights):
        truth=y[:,c]
        ok=np.isfinite(truth)
        gv=np.load(CACHE/f'gaba-{segment}-{c:02}.npy')
        nv=np.load(CACHE/f'tcn-{segment}-{c:02}.npy')
        assert len(gv)==len(nv)==len(truth) and np.isfinite(gv).all() and np.isfinite(nv).all()
        t,g,n=(a[ok].astype('float64') for a in (truth,gv,nv))
        ds=day[ok]
        counts[:,c]=np.bincount(ds,minlength=len(dates))
        cube[:,c,0]=counts[:,c]*weight
        for k,values in enumerate((t,g,n,t*t,g*g,n*n,t*g,t*n,g*n),1):
            cube[:,c,k]=weight*np.bincount(ds,weights=values,minlength=len(dates))
    assert counts.sum()==meta['rows'][segment]
    return dates,cube,counts


def correlation(moments,a):
    w,y,g,n,yy,gg,nn,yg,yn,gn=np.moveaxis(moments,-1,0)
    b=1-a
    p=b*g+a*n
    pp=b*b*gg+a*a*nn+2*a*b*gn
    yp=b*yg+a*yn
    return (yp-y*p/w)/np.sqrt((yy-y*y/w)*(pp-p*p/w))


def summary(cube,a):
    return {name:float(correlation(cube.sum(axis=(0,1)),alpha)) for name,alpha in zip(NAMES,(0,1,a))}


def freeze():
    _,cube,counts=moment_cube('validation')
    m=cube.sum(axis=(0,1))
    grid=np.linspace(0,1,101)
    scores=correlation(m,grid)
    a=float(grid[np.argmax(scores)])
    result=dict(tcn_weight=a,validation_rows=int(counts.sum()),validation=summary(cube,a),
                fixed_half_validation=float(correlation(m,.5)),
                grid_max_weight_percent=int(np.argmax(scores)),validation_asset_rows=counts.sum(0).tolist())
    (CACHE/'frozen.json').write_text(json.dumps(result,indent=2))
    print('Frozen on validation',result['tcn_weight'],result['validation'],flush=True)


def score():
    selected=json.loads((CACHE/'frozen.json').read_text())
    a=selected['tcn_weight']
    dates,cube,counts=moment_cube('test')
    scores=summary(cube,a)
    day_stats=cube.sum(axis=1)
    rng=np.random.default_rng(8586)
    n=len(dates)
    start=rng.integers(n,size=(3000,(n+6)//7))
    draw=((start[:,:,None]+np.arange(7))%n).reshape(3000,-1)[:,:n]
    total=day_stats[draw].sum(axis=1)
    boot={name:correlation(total,alpha) for name,alpha in zip(NAMES,(0,1,a))}
    pairs={}
    for left,right in [(NAMES[1],NAMES[0]),(NAMES[2],NAMES[0]),(NAMES[2],NAMES[1])]:
        bounds=np.quantile(boot[left]-boot[right],[.025,.975])
        pairs[f'{left} minus {right}']=[scores[left]-scores[right],*bounds.tolist()]
    result={**selected,'test_rows':int(counts.sum()),'test':scores,'paired_95':pairs,
            'fixed_half_test':float(correlation(cube.sum(axis=(0,1)),.5)),
            'test_start_utc':pd.Timestamp(int(dates[0])*86400,unit='s',tz='UTC').isoformat()[:10],
            'test_end_utc':pd.Timestamp(int(dates[-1])*86400,unit='s',tz='UTC').isoformat()[:10],
            'test_calendar_days':len(dates),'assets':14}
    RESULT.mkdir(exist_ok=True)
    (RESULT/'scores.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    pd.DataFrame({'model':NAMES,'validation':[selected['validation'][k] for k in NAMES],
                  'test':[scores[k] for k in NAMES]}).to_csv(RESULT/'scores.csv',index=False)
    table=pd.DataFrame({'asset_id':np.arange(14),'asset':info()['names'],'weight':info()['weights'],
                        'test_rows':counts.sum(0)})
    for name,alpha in zip(NAMES,(0,1,a)):
        table[name]=correlation(cube.sum(0),alpha)
    table.to_csv(RESULT/'test_by_asset.csv',index=False)
    print('Scored',result['test_rows'],scores,pairs,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['freeze','score'])
    if ap.parse_args().stage=='freeze':
        freeze()
    else:
        score()
