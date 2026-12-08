"""Select and calibrate on older validation, blend on later validation, then score the frozen revision."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from revised import HERE,BUILD,SAVES,SEEDS,future
from data import CACHE,info,labels
from score import correlation
R=HERE/'result'
CUT=int(pd.Timestamp('2020-05-01',tz='UTC').timestamp())

def matrices(part):
    meta=info();lo,hi=meta['bounds'][part]
    ts=np.load(CACHE/'timestamps.npy',mmap_mode='r')[lo:hi]
    g,old=(np.column_stack([np.load(CACHE/f'{key}-{part}-{a:02}.npy') for a in range(14)]) for key in ['gaba','tcn'])
    return ts,labels(part),g,old,np.array(meta['weights'])

def cube(y,g,p,w,group,mask):
    _,idx=np.unique(group[mask],return_inverse=True)
    days=idx.max()+1
    out=np.zeros((days,10))
    for j in range(14):
        target=y[mask,j];valid=np.isfinite(target);t=target[valid]
        u=g[mask,j][valid].astype(float);v=p[mask,j][valid].astype(float)
        ii=idx[valid];out[:,0]+=w[j]*np.bincount(ii,minlength=days)
        for k,arr in enumerate([t,u,v,t*t,u*u,v*v,t*u,t*v,u*v],1):
            out[:,k]+=w[j]*np.bincount(ii,weights=arr,minlength=days)
    return out

def calibrator(p,y,months,mask):
    slopes=[];centers=[];counts=[]
    for j in range(14):
        ss=[];cs=[]
        for mon in np.unique(months[mask]):
            ix=mask&(months==mon)&np.isfinite(y[:,j])
            if ix.sum()<1000:continue
            v=p[ix,j].astype(float);t=y[ix,j]
            centered=v-v.mean()
            den=centered@centered
            if den<=1e-16:continue
            ss.append(np.clip(centered@(t-t.mean())/den,0,2));cs.append(v.mean())
        slopes.append(float(np.median(ss)) if ss else np.nan)
        centers.append(float(np.median(cs)) if cs else 0.)
        counts.append(len(ss))
    prior=np.nanmedian(slopes)
    local_weight=(2./3.)*np.minimum(1.,np.asarray(counts)/3.)
    scale=(1-local_weight)*prior+local_weight*np.nan_to_num(slopes)
    return dict(slope=scale.tolist(),center=centers,months=counts)

def apply(p,cal):
    return (p-np.array(cal['center']))*np.array(cal['slope'])

def load_val(ep):
    return np.mean([np.load(BUILD/f'val-{s}-{ep:g}.npy') for s in SEEDS],axis=0,dtype='float64')

def freeze():
    R.mkdir(exist_ok=True)
    ts,y,g,old,w=matrices('validation')
    early=ts+16*60<CUT;late=ts>=CUT;full=np.ones(len(ts),bool)
    months=pd.to_datetime(ts,unit='s',utc=True).to_period('M').asi8
    candidates=[]
    for ep in SAVES:
        raw=load_val(ep)
        m=cube(y,g,raw,w,months,early)
        candidates.append([ep,float(np.mean(correlation(m,1))),float(correlation(m.sum(0),1))])
    ep=candidates[int(np.argmax(np.array(candidates)[:,1]))][0]
    raw=load_val(ep);newcal=calibrator(raw,y,months,early);oldcal=calibrator(old,y,months,early)
    new=apply(raw,newcal);oldadj=apply(old,oldcal)
    moment=cube(y,g,new,w,months,late)
    grid=np.linspace(0,1,101)
    objective=np.array([correlation(moment,a).mean() for a in grid])
    alpha=float(grid[np.argmax(objective)])
    old_share=json.loads((CACHE/'frozen.json').read_text())['tcn_weight']
    frame=[]
    for split,mask in [('early_validation',early),('later_validation',late),('full_validation',full)]:
        for name,p in [('GABA',g),('old_TCN',old),('calibrated_old_TCN',oldadj),('shared_raw',raw),('new_TCN',new),
                       ('new_blend',(1-alpha)*g+alpha*new),('old_blend',(1-old_share)*g+old_share*old)]:
            mom=cube(y,g,p,w,months,mask)
            frame.append([split,name,correlation(mom.sum(0),1),correlation(mom,1).mean()])
    pd.DataFrame(frame,columns=['period','model','pooled','mean_monthly']).to_csv(R/'validation_scores.csv',index=False)
    params=dict(epoch=ep,tcn_weight=alpha,new_calibration=newcal,old_calibration=oldcal,
                early_validation_rows=int(np.isfinite(y[early]).sum()),later_validation_rows=int(np.isfinite(y[late]).sum()),
                epoch_selection=candidates)
    (R/'frozen.json').write_text(json.dumps(params,indent=2,allow_nan=False))
    print('FROZEN',ep,alpha,frame,flush=True)

def score_test():
    z=json.loads((R/'frozen.json').read_text())
    ts,y,g,old,w=matrices('test')
    raw=future(z['epoch']);new=apply(raw,z['new_calibration']);oldadj=apply(old,z['old_calibration'])
    old_share=json.loads((CACHE/'frozen.json').read_text())['tcn_weight']
    alpha=z['tcn_weight']
    preds={'GABA':g,'old_TCN':old,'old_blend':(1-old_share)*g+old_share*old,'calibrated_old_TCN':oldadj,'shared_raw':raw,'new_TCN':new,
           'new_blend':(1-alpha)*g+alpha*new}
    ds=ts//86400;dates=np.unique(ds);full=np.ones(len(ts),bool)
    rng=np.random.default_rng(8586);start=rng.integers(len(dates),size=(3000,(len(dates)+6)//7))
    draws=((start[:,:,None]+np.arange(7))%len(dates)).reshape(3000,-1)[:,:len(dates)]
    months=pd.to_datetime(dates,unit='D',utc=True).strftime('%Y-%m').to_numpy()
    scores={};boots={};monthly=[];percoin=[]
    for name,p in preds.items():
        assert np.isfinite(p).all()
        stats=cube(y,g,p,w,ds,full)
        scores[name]=float(correlation(stats.sum(0),1))
        boots[name]=correlation(stats[draws].sum(1),1)
        for m in np.unique(months):monthly.append([m,name,correlation(stats[months==m].sum(0),1)])
        for j in range(14):
            ok=np.isfinite(y[:,j]);percoin.append([j,info()['names'][j],name,ok.sum(),np.corrcoef(y[ok,j],p[ok,j])[0,1]])
    pairs={}
    for l,r in [('new_TCN','old_TCN'),('new_TCN','GABA'),('new_blend','GABA'),('new_blend','old_blend'),
                ('shared_raw','old_TCN'),('new_TCN','shared_raw'),('calibrated_old_TCN','old_TCN')]:
        pairs[f'{l} minus {r}']=[scores[l]-scores[r],*np.quantile(boots[l]-boots[r],[.025,.975]).tolist()]
    official=json.loads((HERE.parent/'split_benchmark/result/scores.json').read_text())['test']
    for ours,theirs in [('GABA','GABA'),('old_TCN','TCN'),('old_blend','GABA + TCN')]:
        np.testing.assert_allclose(scores[ours],official[theirs],rtol=1e-6,atol=1e-9)
    # Independent direct check of the pooled scores using the competition formula.
    ok=np.isfinite(y);ww=np.broadcast_to(w,y.shape)[ok];yy=y[ok];yy-=np.average(yy,weights=ww)
    for name,p in preds.items():
        pp=p[ok].astype('float64');pp-=np.average(pp,weights=ww)
        rho=np.sum(ww*pp*yy)/np.sqrt(np.sum(ww*yy**2)*np.sum(ww*pp**2))
        np.testing.assert_allclose(rho,scores[name],rtol=1e-10,atol=1e-11)
    np.savez_compressed(R/'revised_test_predictions.npz',timestamp=ts,asset_id=np.arange(14),raw_TCN=raw.astype('float32'),
                        TCN=new.astype('float32'),blend=preds['new_blend'].astype('float32'))
    pd.DataFrame(monthly,columns=['month','model','pooled']).to_csv(R/'test_monthly.csv',index=False)
    pd.DataFrame(percoin,columns=['asset_id','asset','model','rows','pearson']).to_csv(R/'test_by_asset.csv',index=False)
    result=dict(test=scores,intervals=pairs,tcn_weight=alpha,epoch=z['epoch'],test_rows=int(ok.sum()))
    (R/'test_scores.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print('TEST',result,flush=True)

if __name__=='__main__':
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='test':score_test()
    else:raise ValueError('Use freeze or test.')
