"""Compare cached features against direct calculations at calendar and chunk boundaries."""
import argparse
import json

import numpy as np
import pandas as pd

from data import CACHE, ROOT, features, info


def check(parts):
    meta=info()
    clock=np.load(CACHE/'timestamps.npy',mmap_mode='r')
    sample=sorted({3500,35999,36000,36001,300000,meta['bounds']['train'][1]-1,
                   meta['bounds']['validation'][0],meta['bounds']['test'][0]-1,
                   meta['bounds']['test'][0],len(clock)-1})
    times=clock[sample]
    wanted=np.unique(np.concatenate([np.arange(t-1000*60,t+60,60) for t in times]))
    slices=[]
    for name in ('train','validation','test'):
        for c in pd.read_csv(parts/f'{name}.csv.gz',usecols=['timestamp','Asset_ID','Close'],chunksize=800000):
            slices.append(c[c.timestamp.isin(wanted)])
    panel=pd.concat(slices).pivot(index='timestamp',columns='Asset_ID',values='Close').reindex(columns=range(14))
    maximum=0.
    for pos,t in zip(sample,times):
        p=panel.reindex(np.arange(t-1000*60,t+60,60)).where(lambda a:a.gt(0)).ffill(limit=100)
        vals={}
        for lag in (60,300,900):
            for family,v in [('return', np.log(p.iloc[-1]/p.iloc[-1-lag])),
                             ('relmean',np.log(p.iloc[-1]/p.iloc[-lag:].mean(skipna=False)))]:
                name=f'{family}_{lag}'
                market=float(v.mean(skipna=True))
                vals[name+'_market']=market
                for asset,value in v.items():
                    vals[f'{name}_coin{asset}']=value
                    vals[f'{name}_excess_coin{asset}']=value-market
        expected=np.asarray([vals[k] for k in meta['columns']])
        actual=features()[pos].astype(float)
        np.testing.assert_allclose(actual,expected,atol=2e-7,rtol=2e-6,equal_nan=True)
        maximum=max(maximum,float(np.nanmax(np.abs(actual-expected))))
    result=dict(columns=174,origins=len(sample),max_abs_error=maximum,checked_utc=[pd.Timestamp(int(t),unit='s',tz='UTC').isoformat() for t in times])
    (ROOT/'result').mkdir(exist_ok=True)
    (ROOT/'result'/'feature_check.json').write_text(json.dumps(result,indent=2))
    print(result,flush=True)


if __name__=='__main__':
    from pathlib import Path
    parser=argparse.ArgumentParser()
    parser.add_argument('split',type=Path)
    check(parser.parse_args().split)
