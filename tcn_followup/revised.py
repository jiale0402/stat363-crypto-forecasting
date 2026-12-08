"""Smaller shared causal TCN consuming the original ordered 174-column tensors."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'split_benchmark'))
from data import CACHE,features,info,labels
from tcn import DEVICE,OFFSETS,inputs,training_scaler
SAVES=(.25,.5,1.,2.,3.,4.)
SEEDS=(8586,1701)
BUILD=HERE/'new'
BATCH=512

class SharedTCN(nn.Module):
    def __init__(self, columns):
        super().__init__()
        own=[[j for j,k in enumerate(columns) if k.endswith('_coin'+str(i))] for i in range(14)]
        market=[j for j,k in enumerate(columns) if k.endswith('_market')]
        assert all(len(a)==12 for a in own) and sorted(sum(own,[])+market)==list(range(174))
        self.register_buffer('own',torch.tensor(own).flatten())
        self.register_buffer('market',torch.tensor(market))
        self.local=nn.Linear(12,12)
        self.market_projection=nn.Linear(6,12,bias=False)
        self.pooled=nn.Linear(12,12,bias=False)
        self.layers=nn.ModuleList(nn.Conv1d(12,12,kernel_size=2,dilation=d) for d in (1,2,4))
        self.dropout=nn.Dropout(.20)
        self.output=nn.Linear(12,1)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)

    def encode_rows(self,x):
        batch,nsteps,_=x.shape
        own=x.index_select(-1,self.own).reshape(batch,nsteps,14,12)
        context=self.market_projection(x.index_select(-1,self.market)).unsqueeze(2)
        each=self.local(own)
        shared=self.pooled(F.gelu(each).mean(2,keepdim=True))
        return each+context+shared

    def forward(self,x):
        batch,nsteps,_=x.shape
        hidden=self.encode_rows(x).permute(0,2,3,1).reshape(batch*14,12,nsteps)
        for conv in self.layers:
            h=F.gelu(conv(F.pad(hidden,(conv.dilation[0],0))))
            hidden=hidden+self.dropout(h)
        return .5*torch.tanh(self.output(hidden[:,:,-1])).reshape(batch,14)

def target_parameters(y):
    count=np.isfinite(y).sum(axis=0)
    prior=43200.
    mean=np.nansum(y,axis=0)/(count+prior)
    variance=(np.nansum(y*y,axis=0)+prior*np.median(np.nanvar(y,axis=0)))/(count+prior)-mean*mean
    return mean.astype('float32'),np.sqrt(variance).astype('float32')

def predict(net,x,orig,ym,ys):
    net.eval();out=[]
    offsets=torch.as_tensor(OFFSETS,device=DEVICE)
    with torch.inference_mode():
        for b in orig.split(1024):
            y=net(x[b[:,None]+35-offsets])
            out.append(y.cpu().numpy()*ys+ym)
    return np.concatenate(out)

def loss_rows(pred,y,ym,ys,segment,epoch,seed):
    rows=[]
    for c in range(14):
        ok=np.isfinite(y[:,c]);t=y[ok,c];e=(pred[ok,c].astype(float)-t)/ys[c];ae=np.abs(e)
        mse=float(np.mean(e**2));huber=float(np.mean(np.where(ae<1.,.5*e**2,ae-.5)))
        rows.append([c,True,seed,epoch,segment,len(e),mse,huber,float(np.mean(((t-ym[c])/ys[c])**2))])
    return rows

def train(seed):
    BUILD.mkdir(exist_ok=True); log=BUILD/f'curves-{seed}.csv'
    if log.exists():return
    meta=info();v0,v1=meta['bounds']['validation'];ty=labels('train');vy=labels('validation')
    eligible=np.flatnonzero(np.isfinite(ty).any(1))
    mu,sd=training_scaler(features(),eligible,v0);ym,ys=target_parameters(ty)
    x=inputs(features(),0,v1,mu,sd).clamp_(-6,6)
    good=torch.as_tensor(eligible,device=DEVICE)
    ty_f=torch.as_tensor(np.nan_to_num((ty-ym)/ys).astype('float32'),device=DEVICE)
    mask=torch.as_tensor(np.isfinite(ty),device=DEVICE)
    w=torch.as_tensor(meta['weights'],dtype=torch.float32,device=DEVICE)
    offsets=torch.as_tensor(OFFSETS,device=DEVICE)
    val_orig=torch.arange(v0,v1,device=DEVICE);tr_orig=torch.arange(v0,device=DEVICE)
    torch.manual_seed(seed);rng=torch.Generator(device=DEVICE).manual_seed(seed)
    net=SharedTCN(meta['columns']).to(DEVICE)
    opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.04,fused=DEVICE.type=='cuda')
    rows=[]
    for e in range(1,5):
        net.train()
        order=good[torch.randperm(len(good),generator=rng,device=DEVICE)]
        batches=order.split(BATCH);steps=len(batches)
        points={steps:float(e)}
        if e==1:points.update({round(.25*steps):.25,round(.5*steps):.5})
        for step,b in enumerate(batches,1):
            opt.zero_grad(set_to_none=True)
            p=net(x[b[:,None]+35-offsets])
            loss=F.smooth_l1_loss(p,ty_f[b],reduction='none'); ww=mask[b]*w
            ((ww*loss).sum()/ww.sum()).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            if step in points:
                ep=points[step];tag=f'{seed}-{ep:g}'
                tr=predict(net,x,tr_orig,ym,ys);val=predict(net,x,val_orig,ym,ys)
                assert np.isfinite(tr).all() and np.isfinite(val).all()
                rows+=loss_rows(tr,ty,ym,ys,'train',ep,seed)+loss_rows(val,vy,ym,ys,'validation',ep,seed)
                np.save(BUILD/f'val-{tag}.npy',val)
                torch.save(dict(state={k:v.detach().cpu() for k,v in net.state_dict().items()},
                                mean=torch.from_numpy(mu),scale=torch.from_numpy(sd),target_mean=torch.from_numpy(ym),
                                target_scale=torch.from_numpy(ys)),BUILD/f'weights-{tag}.pt')
                print('seed',seed,'epoch',ep,flush=True)
                net.train()
    pd.DataFrame(rows,columns=['asset','robust','seed','epoch','segment','rows','mse','objective','reference_mse']).to_csv(log,index=False)

def future(epoch):
    meta=info();lo,hi=meta['bounds']['test'];preds=[]
    for seed in SEEDS:
        c=torch.load(BUILD/f'weights-{seed}-{epoch:g}.pt',map_location='cpu',weights_only=True)
        x=inputs(features(),lo,hi,c['mean'].numpy(),c['scale'].numpy()).clamp_(-6,6)
        net=SharedTCN(meta['columns']).to(DEVICE);net.load_state_dict(c['state'])
        preds.append(predict(net,x,torch.arange(hi-lo,device=DEVICE),c['target_mean'].numpy(),c['target_scale'].numpy()))
    return np.mean(preds,axis=0,dtype='float64')

if __name__=='__main__':
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False
    for seed in SEEDS:train(seed)
