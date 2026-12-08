"""Fit the four-member 35-minute TCN independently for each forecast asset."""
import argparse
import json
import os
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from data import CACHE, ROOT, features, info, labels
from network_definition import TemporalNet

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OFFSETS = np.arange(35, -1, -5)
NET_DIR = ROOT / 'nets'
SEEDS = (8586, 1701)
CHECKS = (1, 3, 6)


def training_scaler(x, fit, length):
    used = np.zeros(length, dtype=bool)
    for offset in OFFSETS:
        earlier = fit - offset
        used[earlier[earlier >= 0]] = True
    count = np.zeros(x.shape[1], dtype=np.int64)
    sums = np.zeros(x.shape[1])
    squares = np.zeros(x.shape[1])
    for pos in range(0, length, 32768):
        mask = used[pos:pos+32768]
        values = x[pos:pos+len(mask)][mask].astype(np.float64)
        valid = np.isfinite(values)
        count += valid.sum(0)
        values[~valid] = 0
        sums += values.sum(0)
        squares += np.einsum('ij,ij->j',values,values)
    mean = sums / np.maximum(count,1)
    scale = np.sqrt(np.maximum(squares / np.maximum(count,1) - mean**2,0))
    scale[scale < 1e-8] = 1
    return mean.astype(np.float32),scale.astype(np.float32)


def inputs(x, lo, hi, mean, scale):
    # Prepend exactly 35 positions so every origin can retrieve all eight snapshots.
    arr = torch.zeros((hi-lo+35, x.shape[1]),dtype=torch.float32,device=DEVICE)
    start = max(0, lo-35)
    mu = torch.as_tensor(mean,device=DEVICE)
    sigma = torch.as_tensor(scale,device=DEVICE)
    for i in range(start, hi, 32768):
        stop = min(i+32768,hi)
        raw = torch.as_tensor(x[i:stop].copy(),device=DEVICE)
        arr[i-lo+35:stop-lo+35] = torch.nan_to_num((raw-mu)/sigma, nan=0.,posinf=0.,neginf=0.)
    return arr


def forecast(model, tensor, indices, offsets, ym, ys):
    model.eval()
    outs = []
    with torch.inference_mode():
        for b in indices.split(4096):
            pred = model(tensor[b[:,None]-offsets])
            outs.append(pred.cpu().numpy())
    return np.concatenate(outs)*ys + ym


def files(asset, robust, seed):
    key = f'{asset:02}-{"robust" if robust else "ordinary"}-{seed}'
    return NET_DIR/f'{key}.pt', CACHE/f'val-{key}.npy'


def train_asset(asset):
    x = features()
    meta = info()
    ti, tj = meta['bounds']['train']
    vi, vj = meta['bounds']['validation']
    assert ti==0 and tj==vi
    y = labels('train')[:,asset]
    vy = labels('validation')[:,asset]
    good = np.flatnonzero(np.isfinite(y))
    mean, scale = training_scaler(x, good, tj)
    ym, ys = float(y[good].mean()),float(y[good].std())
    ys=max(ys,1e-8)
    tar = torch.as_tensor(((y-ym)/ys).astype('float32'),device=DEVICE)
    tensor = inputs(x, 0, vj, mean, scale)
    fit = torch.as_tensor(good,device=DEVICE)
    val = torch.arange(vi+35,vj+35,device=DEVICE)
    mask = np.isfinite(vy)
    offsets = torch.as_tensor(OFFSETS,device=DEVICE)
    for robust in (False,True):
        # Train ordinary members first. The clipped representation is used only by Huber members.
        if robust:
            tensor.clamp_(-8.,8.)
        for seed in SEEDS:
            path, val_path = files(asset,robust,seed)
            if path.exists() and val_path.exists():
                continue
            start = monotonic()
            torch.manual_seed(seed)
            rng = torch.Generator(device=DEVICE).manual_seed(seed)
            model = TemporalNet(174).to(DEVICE)
            optimizer = torch.optim.AdamW(model.parameters(),lr=.001,fused=(DEVICE.type=='cuda'))
            best = float('inf')
            choices = []
            for ep in range(1,max(CHECKS)+1):
                model.train()
                indices = fit[torch.randperm(len(fit),generator=rng,device=DEVICE)]
                for batch in indices.split(1024):
                    data = tensor[batch[:,None]+35-offsets]
                    optimizer.zero_grad(set_to_none=True)
                    p = model(data)
                    loss = F.smooth_l1_loss(p,tar[batch]) if robust else F.mse_loss(p,tar[batch])
                    loss.backward()
                    optimizer.step()
                if ep in CHECKS:
                    pred = forecast(model,tensor,val,offsets,ym,ys)
                    mse = float(np.mean((pred[mask]-vy[mask])**2))
                    if not np.isfinite(mse):
                        raise ValueError(f'Nonfinite validation error for asset {asset}.')
                    choices.append([ep,mse])
                    if mse < best:
                        best = mse
                        best_pred = pred
                        checkpoint = dict(state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                            mean=torch.from_numpy(mean),scale=torch.from_numpy(scale),
                            target_mean=ym,target_scale=ys,asset=asset,seed=seed,robust=robust,epoch=ep)
            checkpoint['validation_mse'] = choices
            np.save(val_path, best_pred)
            tmp = path.with_suffix('.partial')
            torch.save(checkpoint,tmp)
            os.replace(tmp,path)
            print('Fit asset',asset,'robust',robust,'seed',seed,'epoch',checkpoint['epoch'],
                  'seconds',round(monotonic()-start,1),flush=True)
    preds = [np.load(files(asset,r,s)[1]) for r in (False,True) for s in SEEDS]
    np.save(CACHE/f'tcn-validation-{asset:02}.npy',np.mean(preds,axis=0,dtype='float64').astype('float32'))


def test_asset(asset):
    lo,hi = info()['bounds']['test']
    idx = torch.arange(35,hi-lo+35,device=DEVICE)
    offsets = torch.as_tensor(OFFSETS,device=DEVICE)
    predictions = []
    for robust in (False,True):
        for seed in SEEDS:
            rec = torch.load(files(asset,robust,seed)[0],map_location='cpu',weights_only=True)
            if robust==False and seed==SEEDS[0]:
                tensor=inputs(features(),lo,hi,rec['mean'].numpy(),rec['scale'].numpy())
            if robust and seed==SEEDS[0]:
                tensor.clamp_(-8.,8.)
            model=TemporalNet(174).to(DEVICE)
            model.load_state_dict(rec['state'])
            predictions.append(forecast(model,tensor,idx,offsets,rec['target_mean'],rec['target_scale']))
    np.save(CACHE/f'tcn-test-{asset:02}.npy',np.mean(predictions,axis=0,dtype='float64').astype('float32'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['fit','test'])
    a=p.parse_args()
    if a.stage=='test' and not (CACHE/'frozen.json').is_file():
        raise ValueError('Freeze validation selection before test inference.')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    NET_DIR.mkdir(exist_ok=True)
    print('TCN on',DEVICE,torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else '',flush=True)
    for coin in [1,6,0,3,4,2,7,8,9,10,11,12,13,5]:
        train_asset(coin) if a.stage=='fit' else test_asset(coin)
