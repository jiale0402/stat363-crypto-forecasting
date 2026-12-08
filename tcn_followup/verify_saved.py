"""Recompute the three final weighted correlations from exported forecasts and the official split."""
import sys
import json
from pathlib import Path

import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'split_benchmark'))
from data import CACHE,info,labels
def verify():
    r=HERE/'result';read=lambda k:json.loads((r/k).read_text())
    s=read('test_scores.json');z=read('frozen.json')
    meta=info();lo,hi=meta['bounds']['test'];y=labels('test');mask=np.isfinite(y);w=np.broadcast_to(meta['weights'],y.shape)[mask]
    yy=y[mask];yy-=np.average(yy,weights=w)
    with np.load(r/'revised_test_predictions.npz') as f:
        np.testing.assert_array_equal(f['timestamp'],np.load(CACHE/'timestamps.npy',mmap_mode='r')[lo:hi])
        g=np.column_stack([np.load(CACHE/f'gaba-test-{i:02}.npy') for i in range(14)])
        raw=f['raw_TCN'];new=f['TCN'];blend=f['blend']
        cal=z['new_calibration'];a=z['tcn_weight']
        np.testing.assert_allclose((raw-np.array(cal['center']))*np.array(cal['slope']),new,rtol=3e-6,atol=2e-8)
        np.testing.assert_allclose((1-a)*g+a*new,blend,rtol=3e-6,atol=2e-8)
        assert mask.sum()==s['test_rows']
        for name,p in [('GABA',g),('shared_raw',raw),('new_TCN',new),('new_blend',blend)]:
            pc=p[mask].astype(float);pc-=np.average(pc,weights=w)
            score=float(np.sum(w*yy*pc)/np.sqrt(np.sum(w*yy**2)*np.sum(w*pc**2)))
            assert abs(score-s['test'][name])<1e-8
            print('Verified',name,score,flush=True)
if __name__=='__main__':verify()
