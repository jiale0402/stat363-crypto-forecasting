"""Separate temporal perturbation from prediction averaging on historical Validation."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"tcn_followup"))
from revised import BUILD, DEVICE, OFFSETS, SEEDS, SharedTCN, inputs, features, info
from evaluate import R, apply, correlation, cube, matrices, load_val


def audit(destination):
    meta = info()
    config = json.loads((R/"frozen.json").read_text())
    calibration = config["new_calibration"]
    epoch = config["epoch"]
    statistics = [[] for _ in range(5)]
    for block in ("validation", "test"):  # Both are parts of the paper's Validation period.
        ts, targets, _, _, weights = matrices(block)
        if block == "validation":
            ordered = apply(load_val(epoch), calibration)
        else:
            with np.load(R/"revised_test_predictions.npz") as f:
                ordered = f["TCN"].astype(float)
        lo, hi = meta["bounds"][block]
        shuffled = np.zeros((4, hi-lo, 14), dtype="float64")
        offsets = torch.as_tensor(OFFSETS, device=DEVICE)
        for seed in SEEDS:
            ckpt = torch.load(BUILD/f"weights-{seed}-{epoch:g}.pt", map_location="cpu", weights_only=True)
            x = inputs(features(),lo,hi,ckpt["mean"].numpy(),ckpt["scale"].numpy()).clamp_(-6,6)
            net = SharedTCN(meta["columns"]).to(DEVICE)
            net.load_state_dict(ckpt["state"])
            net.eval()
            random = torch.Generator(device=DEVICE).manual_seed(47520)
            with torch.inference_mode():
                for start in range(0,hi-lo,1024):
                    end = min(hi-lo,start+1024)
                    origin = torch.arange(start,end,device=DEVICE)
                    history = x[origin[:,None]+35-offsets]
                    for i in range(4):
                        index = torch.rand((len(origin),7),device=DEVICE,generator=random).argsort(1)
                        earlier = history[:,:7].gather(1,index[:,:,None].expand(-1,-1,174))
                        varied = torch.cat((earlier,history[:,7:]),dim=1)
                        prediction = net(varied).cpu().numpy()
                        prediction = prediction*ckpt["target_scale"].numpy()+ckpt["target_mean"].numpy()
                        shuffled[i,start:end] += prediction/len(SEEDS)
        days = ts//86400
        full = np.ones(len(ts),dtype=bool)
        for i, raw in enumerate([*shuffled, shuffled.mean(0)]):
            stats = cube(targets,ordered,apply(raw,calibration),weights,days,full)
            statistics[i].append(pd.DataFrame(stats,index=np.unique(days)))
    daily = np.stack([pd.concat(x).groupby(level=0).sum().sort_index().to_numpy() for x in statistics])
    totals = daily.sum(1)
    ordered = float(correlation(totals[0],0))
    shuffled_r = correlation(totals,1)
    n = daily.shape[1]
    starts = np.random.default_rng(8586).integers(n,size=(3000,(n+6)//7))
    sample = ((starts[:,:,None]+np.arange(7))%n).reshape(3000,-1)[:,:n]
    ordered_boot = correlation(daily[0][sample].sum(1),0)
    shuffled_boot = np.mean([correlation(v[sample].sum(1),1) for v in daily[:4]],axis=0)
    result = {"set":"Validation","ordered":ordered, "individual_shuffled":shuffled_r[:4].tolist(),
              "mean_individual_r":float(shuffled_r[:4].mean()),"r_of_mean_predictions":float(shuffled_r[4]),
              "ordered_minus_mean_individual_r":float(ordered-shuffled_r[:4].mean()),
              "paired_95":np.quantile(ordered_boot-shuffled_boot,[.025,.975]).tolist()}
    destination.mkdir(parents=True,exist_ok=True)
    (destination/"permutation_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination",type=Path)
    torch.set_num_threads(1)
    audit(parser.parse_args().destination)
