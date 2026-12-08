"""Replay the original 56 fits and log train/validation losses after every epoch in eval mode."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'split_benchmark'))
from data import features,info,labels
from tcn import inputs,forecast,files,OFFSETS,DEVICE,SEEDS
from network_definition import TemporalNet

def measured(pred,target,center,scale,robust):
    diff=(pred.astype('float64')-target)/scale
    ab=np.abs(diff)
    mse=float(np.mean(diff*diff))
    obj=float(np.mean(np.where(ab<1.,.5*diff*diff,ab-.5))) if robust else mse
    ref=float(np.mean(((target-center)/scale)**2))
    return mse,obj,ref

def run(asset):
    output=HERE/'replay'/f'{asset:02}.csv'
    if output.is_file():return
    lo,hi=info()['bounds']['validation']
    y=labels('train')[:,asset];vy=labels('validation')[:,asset]
    it=np.flatnonzero(np.isfinite(y));iv=np.flatnonzero(np.isfinite(vy))
    modelrec=torch.load(files(asset,False,SEEDS[0])[0],map_location='cpu',weights_only=True)
    ym,ys=modelrec['target_mean'],modelrec['target_scale']
    x=inputs(features(),0,hi,modelrec['mean'].numpy(),modelrec['scale'].numpy())
    tar=torch.as_tensor(((y-ym)/ys).astype('float32'),device=DEVICE)
    fit=torch.as_tensor(it,device=DEVICE); train_orig=fit+35
    # Eval at all validation positions, exactly as the archived scorer did, then mask.
    val_orig=torch.arange(lo+35,hi+35,device=DEVICE)
    offsets=torch.as_tensor(OFFSETS,device=DEVICE);rows=[]
    for robust in (False,True):
        if robust:x.clamp_(-8.,8.)
        for seed in SEEDS:
            rec=torch.load(files(asset,robust,seed)[0],map_location='cpu',weights_only=True)
            original=dict(rec['validation_mse'])
            torch.manual_seed(seed)
            rng=torch.Generator(device=DEVICE).manual_seed(seed)
            model=TemporalNet(174).to(DEVICE)
            opt=torch.optim.AdamW(model.parameters(),lr=.001,fused=DEVICE.type=='cuda')
            for ep in range(1,7):
                model.train()
                indices=fit[torch.randperm(len(fit),generator=rng,device=DEVICE)]
                for b in indices.split(1024):
                    h=x[b[:,None]+35-offsets]
                    opt.zero_grad(set_to_none=True)
                    p=model(h);loss=F.smooth_l1_loss(p,tar[b]) if robust else F.mse_loss(p,tar[b])
                    loss.backward();opt.step()
                tp=forecast(model,x,train_orig,offsets,ym,ys)
                vp=forecast(model,x,val_orig,offsets,ym,ys)[iv]
                train=measured(tp,y[it],ym,ys,robust)
                val=measured(vp,vy[iv],ym,ys,robust)
                mse=val[0]*ys*ys
                assert np.isfinite(mse) and np.isfinite(train).all()
                for segment,values,n in [('train',train,len(it)),('validation',val,len(iv))]:
                    rows.append([asset,robust,seed,ep,segment,n,*values,mse/original[ep] if ep in original else np.nan])
    pd.DataFrame(rows,columns=['asset','robust','seed','epoch','segment','rows','mse','objective','reference_mse','replay_val_ratio']).to_csv(output,index=False)
    print('replayed',asset,flush=True)

if __name__=='__main__':
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False
    (HERE/'replay').mkdir(exist_ok=True)
    for asset in range(14):run(asset)
