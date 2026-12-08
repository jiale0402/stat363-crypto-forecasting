"""Post-hoc test of the frozen revised TCN: permute past snapshots, retain the current one."""
import json
import numpy as np
import torch
from revised import SharedTCN,HERE,BUILD,SEEDS,OFFSETS,DEVICE,inputs,features,info
from evaluate import R,matrices,apply,cube,correlation

def run():
    z=json.loads((R/'frozen.json').read_text())
    ts,y,g,old,w=matrices('test');meta=info();lo,hi=meta['bounds']['test']
    off=torch.as_tensor(OFFSETS,device=DEVICE)
    ordered=[];shuffled=[]
    for seed in SEEDS:
        c=torch.load(BUILD/f'weights-{seed}-{z["epoch"]:g}.pt',map_location='cpu',weights_only=True)
        arr=inputs(features(),lo,hi,c['mean'].numpy(),c['scale'].numpy()).clamp_(-6,6)
        net=SharedTCN(meta['columns']).to(DEVICE);net.load_state_dict(c['state']);net.eval()
        generator=torch.Generator(device=DEVICE).manual_seed(47520)
        exact=[];permuted=[]
        with torch.inference_mode():
            for b in torch.arange(hi-lo,device=DEVICE).split(1024):
                h=arr[b[:,None]+35-off]
                def units(p):return p.cpu().numpy()*c['target_scale'].numpy()+c['target_mean'].numpy()
                exact.append(units(net(h)))
                # Average four permutations; every perturbed history keeps its full current vector.
                sims=[]
                for _ in range(4):
                    order=torch.rand((len(b),7),device=DEVICE,generator=generator).argsort(1)
                    past=h[:,:7].gather(1,order[:,:,None].expand(-1,-1,174))
                    sims.append(net(torch.cat([past,h[:,7:]],dim=1)))
                permuted.append(units(torch.stack(sims).mean(0)))
        ordered.append(np.concatenate(exact));shuffled.append(np.concatenate(permuted))
    p=apply(np.mean(ordered,axis=0,dtype='float64'),z['new_calibration'])
    s=apply(np.mean(shuffled,axis=0,dtype='float64'),z['new_calibration'])
    days=ts//86400; dates=np.unique(days)
    stats=cube(y,p,s,w,days,np.ones(len(ts),bool));m=stats.sum(0)
    o=float(correlation(m,0));q=float(correlation(m,1))
    scored=json.loads((R/'test_scores.json').read_text())['test']['new_TCN']
    np.testing.assert_allclose(o,scored,atol=1e-10)
    rng=np.random.default_rng(8586);st=rng.integers(len(dates),size=(3000,(len(dates)+6)//7))
    draw=((st[:,:,None]+np.arange(7))%len(dates)).reshape(3000,-1)[:,:len(dates)]
    boot=stats[draw].sum(1);interval=np.quantile(correlation(boot,0)-correlation(boot,1),[.025,.975])
    res=dict(ordered=o,shuffled_past=q,difference=o-q,paired_95=interval.tolist(),
             test_rows=int(np.isfinite(y).sum()),permutations_per_origin=4)
    (R/'exploratory_order_check.json').write_text(json.dumps(res,indent=2));print(res,flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;run()
