"""Forward-only replication using the final frozen model on the later official supplement."""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'tcn_followup'))
from revised import SharedTCN, BUILD, SEEDS, DEVICE, OFFSETS, inputs, predict
from evaluate import apply, cube, correlation, R
from data import ROOT,info,features,labels
from feature_definition import market_features

def shuffle_history(net, tensor, count, checkpoint):
    """Average four forecast-time permutations per origin, always keeping the current row."""
    generator = torch.Generator(device=DEVICE).manual_seed(47520)
    offsets = torch.as_tensor(OFFSETS, device=DEVICE)
    means = checkpoint['target_mean'].numpy()
    scales = checkpoint['target_scale'].numpy()
    forecasts = []
    net.eval()
    with torch.inference_mode():
        for batch in torch.arange(count, device=DEVICE).split(1024):
            history = tensor[batch[:, None] + 35 - offsets]
            simulations = []
            for _ in range(4):
                order = torch.rand((len(batch), 7), device=DEVICE, generator=generator).argsort(1)
                past = history[:, :7].gather(1, order[:, :, None].expand(-1, -1, 174))
                simulations.append(net(torch.cat((past, history[:, 7:]), dim=1)))
            pooled = torch.stack(simulations).mean(0).cpu().numpy()
            forecasts.append(pooled * scales + means)
    return np.concatenate(forecasts)


def supplement_panel(data):
    """Build the same 174-column panel and 1,100-minute warm-up for all Test forecasts."""
    meta=info()
    raw=pd.read_csv(data/'supplemental_train.csv',usecols=['timestamp','Asset_ID','Close','Target'])
    start,end=int(raw.timestamp.min()),int(raw.timestamp.max())
    warm=1100
    pre=[]
    for frame in pd.read_csv(data/'train.csv',usecols=['timestamp','Asset_ID','Close'],chunksize=500000):
        ix=frame.timestamp.between(start-warm*60,start-1)
        if ix.any():pre.append(frame[ix])
    assert pre
    ix=np.arange(start-warm*60,end+60,60)
    price=pd.concat([*pre,raw[['timestamp','Asset_ID','Close']]]).pivot(index='timestamp',columns='Asset_ID',values='Close').reindex(index=ix,columns=range(14))
    feat=market_features(price)
    assert list(feat)==meta['columns']
    x=np.ascontiguousarray(feat.to_numpy());lo=warm
    targets=raw.pivot(index='timestamp',columns='Asset_ID',values='Target').reindex(index=ix[lo:],columns=range(14)).to_numpy()
    return ix, x, lo, targets


def run(data, dest):
    z=json.loads((R/'frozen.json').read_text());meta=info()
    ix,x,lo,targets=supplement_panel(data)
    hi=len(ix)
    preds=[]
    shuffled=[]
    for seed in SEEDS:
        rec=torch.load(BUILD/f'weights-{seed}-{z["epoch"]:g}.pt',map_location='cpu',weights_only=True)
        tensor=inputs(x,lo,hi,rec['mean'].numpy(),rec['scale'].numpy()).clamp_(-6,6)
        net=SharedTCN(meta['columns']).to(DEVICE);net.load_state_dict(rec['state'])
        preds.append(predict(net,tensor,torch.arange(hi-lo,device=DEVICE),rec['target_mean'].numpy(),rec['target_scale'].numpy()))
        shuffled.append(shuffle_history(net, tensor, hi-lo, rec))
    shuffled_forecast=apply(np.mean(shuffled,axis=0,dtype='float64'),z['new_calibration'])
    p=apply(np.mean(preds,axis=0,dtype='float64'),z['new_calibration'])
    g=np.empty_like(p)
    for j in range(14):
        members=[lgb.Booster(model_file=str(ROOT/'trees'/f'{j:02}-{fold}.txt')) for fold in range(7)]
        for k in range(lo,hi,32000):
            stop=min(k+32000,hi)
            g[k-lo:stop-lo,j]=np.median([m.predict(x[k:stop],num_threads=6) for m in members],axis=0)
    w=np.array(meta['weights']);days=ix[lo:]//86400
    results={}
    conditional={}
    order_tests={}
    seed_scores={}
    for key,inds in [('all14',np.arange(14)),('reserved12',np.array([j for j in range(14) if j not in (1,6)]))]:
        y=targets.copy();y[:,np.setdiff1d(np.arange(14),inds)]=np.nan
        moment=cube(y,g,p,w,days,np.ones(len(y),bool));daily=moment[moment[:,0]>0];m=daily.sum(0)
        rng=np.random.default_rng(8586);n=len(daily)
        start_days=rng.integers(n,size=(3000,(n+6)//7))
        draws=((start_days[:,:,None]+np.arange(7))%n).reshape(3000,-1)[:,:n]
        boot=daily[draws].sum(1)
        result={'rows':int(np.isfinite(y).sum()),'days':n}
        for name,a in [('GABA',0),('TCN',1),('blend',z['tcn_weight'])]:
            score=float(correlation(m,a))
            result[name]=score
            if a:result[name+'_minus_GABA']=[score-float(correlation(m,0)),*np.quantile(correlation(boot,a)-correlation(boot,0),[.025,.975]).tolist()]
            mask=np.isfinite(y);wy=np.broadcast_to(w,y.shape)[mask];t=y[mask];v=((1-a)*g+a*p)[mask]
            t=t-np.average(t,weights=wy);v=v-np.average(v,weights=wy)
            assert abs(np.sum(wy*t*v)/np.sqrt(np.sum(wy*t*t)*np.sum(wy*v*v))-score)<1e-9
        # Descriptive residual association. The same paired day draws retain serial dependence.
        def residual_association(moments):
            sw, sy, sg, sp, yy, gg, pp, yg, yp, gp = np.moveaxis(moments,-1,0)
            gvar = gg - sg*sg/sw
            yvar = yy - sy*sy/sw
            pvar = pp - sp*sp/sw
            yg, yp, gp = yg-sy*sg/sw, yp-sy*sp/sw, gp-sg*sp/sw
            return (yp-yg*gp/gvar) / np.sqrt((yvar-yg*yg/gvar)*(pvar-gp*gp/gvar))
        conditional[key] = [float(residual_association(m)),
                            *np.quantile(residual_association(boot), [.025,.975]).tolist()]
        valid_rows = np.isfinite(y)
        panel_weights = np.broadcast_to(w,y.shape)[valid_rows]
        truth = y[valid_rows]
        centered = truth - np.average(truth,weights=panel_weights)
        seed_scores[key] = {}
        for seed, path in zip(SEEDS, preds):
            values = apply(path,z['new_calibration'])[valid_rows]
            values = values - np.average(values,weights=panel_weights)
            seed_scores[key][str(seed)] = float(np.sum(panel_weights*centered*values)/
                np.sqrt(np.sum(panel_weights*centered**2)*np.sum(panel_weights*values**2)))
        paired = cube(y,p,shuffled_forecast,w,days,np.ones(len(y),bool))
        paired = paired[paired[:,0]>0]
        total = paired.sum(0)
        ordered_r, shuffled_r = float(correlation(total,0)), float(correlation(total,1))
        bootstrap = paired[draws].sum(1)
        difference = correlation(bootstrap,0) - correlation(bootstrap,1)
        order_tests[key] = dict(ordered=ordered_r, shuffled=shuffled_r, difference=ordered_r-shuffled_r,
                                paired_95=np.quantile(difference,[.025,.975]).tolist())
        results[key]=result
    # Apply historical validation thresholds to the later, reserved asset-periods.
    va, vb = meta['bounds']['validation']
    vtargets = labels('validation')
    hour, large_target = np.full(targets.shape, np.nan), np.zeros(targets.shape, bool)
    for j in range(14):
        col = meta['columns'].index(f'return_60_excess_coin{j}')
        valid = np.isfinite(vtargets[:, j])
        hourly_limit = np.nanquantile(np.abs(features()[va:vb, col][valid]), .80)
        target_limit = np.quantile(np.abs(vtargets[:, j][valid]), .99)
        prior = np.abs(x[lo:, col])
        hour[:, j] = np.where(np.isfinite(prior), prior > hourly_limit, np.nan)
        large_target[:, j] = np.abs(targets[:, j]) > target_limit
    valid = np.isfinite(targets)
    valid[:, [1, 6]] = False
    masks = {'all': valid, 'ordinary prior move': valid & (hour == 0),
             'large prior move': valid & (hour == 1), 'missing prior move': valid & np.isnan(hour),
             'ordinary realized target': valid & ~large_target, 'extreme realized target': valid & large_target}
    rows = []
    for model, pred in [('zero',np.zeros_like(g)),('GABA',g), ('TCN',p), ('blend',(1-z['tcn_weight'])*g + z['tcn_weight']*p)]:
        err = (targets-pred)*10000
        weights = np.broadcast_to(w, targets.shape)
        total_sse = np.sum(weights[valid]*err[valid]**2)
        for group, eligible in masks.items():
            if not eligible.any():
                continue
            e, ww = err[eligible], weights[eligible]
            rows.append([model, group, int(eligible.sum()), np.average(np.abs(e),weights=ww),
                         np.sqrt(np.average(e**2,weights=ww)), np.sum(ww*e**2)/total_sse])
    dest.mkdir(parents=True, exist_ok=True)
    (dest/'forward_order_check.json').write_text(json.dumps(order_tests,indent=2))
    (dest/'forward_seed_scores.json').write_text(json.dumps(seed_scores,indent=2))
    (dest/'forward_partial_correlation.json').write_text(json.dumps(conditional,indent=2))
    pd.DataFrame(rows, columns=['model','group','rows','mae_bp','rmse_bp','sse_share']).to_csv(dest/'forward_error_groups.csv',index=False)
    (dest/'forward_results.json').write_text(json.dumps(results,indent=2));print(results,flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);run(Path(sys.argv[1]),Path(sys.argv[2]))
