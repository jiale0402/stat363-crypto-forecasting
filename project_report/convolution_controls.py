"""Matched, validation-only controls for the shared temporal convolutional network."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tcn_followup"))
from revised import SharedTCN, BATCH, BUILD, DEVICE, OFFSETS, SAVES, SEEDS, inputs, predict
from evaluate import CUT, R, apply, calibrator, correlation, cube, load_val
from data import CACHE, features, info, labels


class CurrentRowTCN(SharedTCN):
    def forward(self, x):
        # All temporal taps remain trainable; history is withheld at both fit and inference.
        return super().forward(x[:, -1:].expand_as(x))


class OrderedDense(SharedTCN):
    def __init__(self, columns):
        super().__init__(columns)
        self.layers = nn.ModuleList([nn.Linear(96, 6), nn.Linear(6, 16), nn.Linear(16, 12)])

    def forward(self, x):
        encoded = self.encode_rows(x)
        # Every lag has its own fixed position. Dense layers have no sliding temporal filter.
        h = encoded.permute(0, 2, 1, 3).flatten(2)
        for layer in self.layers:
            h = self.dropout(F.gelu(layer(h)))
        return .5 * torch.tanh(self.output(encoded[:, -1] + h)).squeeze(-1)


MODELS = {"current_row_tcn": CurrentRowTCN, "ordered_dense": OrderedDense}


def fit(seed, name, dest):
    last = dest / f"{name}-{seed}-4.pt"
    if last.exists():
        return
    meta = info()
    end_train, end_early = meta["bounds"]["validation"]
    # Same Train-only scaling as the saved reference; no learned network weights are copied.
    ref = torch.load(BUILD / f"weights-{seed}-4.pt", map_location="cpu", weights_only=True)
    x = inputs(features(), 0, end_early, ref["mean"].numpy(), ref["scale"].numpy()).clamp_(-6, 6)
    y = labels("train")
    ym, ys = ref["target_mean"].numpy(), ref["target_scale"].numpy()
    good = torch.as_tensor(np.flatnonzero(np.isfinite(y).any(1)), device=DEVICE)
    mask = torch.as_tensor(np.isfinite(y), device=DEVICE)
    target = torch.as_tensor(np.nan_to_num((y-ym)/ys).astype("float32"), device=DEVICE)
    w = torch.as_tensor(meta["weights"], dtype=torch.float32, device=DEVICE)
    offsets = torch.as_tensor(OFFSETS, device=DEVICE)
    orig = torch.arange(end_train, end_early, device=DEVICE)
    torch.manual_seed(seed)
    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    net = MODELS[name](meta["columns"]).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=.0006, weight_decay=.04, fused=DEVICE.type=="cuda")
    for epoch in range(1, 5):
        net.train()
        batches = good[torch.randperm(len(good), generator=rng, device=DEVICE)].split(BATCH)
        n = len(batches)
        checks = {n: float(epoch)}
        if epoch == 1:
            checks.update({round(n*.25): .25, round(n*.5): .5})
        for step, b in enumerate(batches, 1):
            opt.zero_grad(set_to_none=True)
            prediction = net(x[b[:, None] + 35 - offsets])
            weighted_mask = mask[b] * w
            loss = F.smooth_l1_loss(prediction, target[b], reduction="none")
            ((weighted_mask * loss).sum() / weighted_mask.sum()).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            if step in checks:
                ep = checks[step]
                tag = f"{name}-{seed}-{ep:g}"
                pred = predict(net, x, orig, ym, ys)
                assert np.isfinite(pred).all()
                np.save(dest / f"{tag}.npy", pred)
                temp = dest / f"{tag}.partial"
                torch.save(net.state_dict(), temp)
                temp.replace(dest / f"{tag}.pt")
                net.train()
        print(name, seed, "epoch", epoch, flush=True)


def validation_predictions(name, epoch, seed, dest):
    meta = info()
    lo, hi = meta["bounds"]["test"]  # Second historical Validation block.
    ref = torch.load(BUILD/f"weights-{seed}-{epoch:g}.pt", map_location="cpu", weights_only=True)
    x = inputs(features(), lo, hi, ref["mean"].numpy(), ref["scale"].numpy()).clamp_(-6, 6)
    if name == "ordered_tcn":
        net = SharedTCN(meta["columns"]).to(DEVICE)
        net.load_state_dict(ref["state"])
        earlier = np.load(BUILD/f"val-{seed}-{epoch:g}.npy")
    else:
        net = MODELS[name](meta["columns"]).to(DEVICE)
        net.load_state_dict(torch.load(dest/f"{name}-{seed}-{epoch:g}.pt",map_location=DEVICE,weights_only=True))
        earlier = np.load(dest/f"{name}-{seed}-{epoch:g}.npy")
    later = predict(net,x,torch.arange(hi-lo,device=DEVICE),ref["target_mean"].numpy(),ref["target_scale"].numpy())
    return np.concatenate([earlier, later])


def pooled_score(y, p, w):
    good = np.isfinite(y)
    weights = np.broadcast_to(w,y.shape)[good]
    target, pred = y[good], p[good].astype(float)
    target -= np.average(target,weights=weights)
    pred -= np.average(pred,weights=weights)
    return float(np.sum(weights*target*pred)/np.sqrt(np.sum(weights*target**2)*np.sum(weights*pred**2)))


def trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def summarize(dest):
    meta = info()
    lo, v1 = meta["bounds"]["validation"]
    end = meta["bounds"]["test"][1]
    ts = np.load(CACHE/"timestamps.npy",mmap_mode="r")[lo:end]
    y = np.concatenate([labels("validation"), labels("test")])
    w = np.array(meta["weights"])
    assert int(np.isfinite(y).sum()) == 12_783_146
    months = pd.to_datetime(ts,unit="s",utc=True).strftime("%Y-%m").to_numpy()
    fit_mask = ts + 16*60 < CUT
    later = ts >= CUT
    result = {"primary": "Validation from 2020-05-01 UTC onward", "rows":int(np.isfinite(y[later]).sum()), "models":{}, "contrasts":{}}
    preds = {}
    raw_four = {}
    for name, factory in {"ordered_tcn":SharedTCN, **MODELS}.items():
        candidates = []
        for ep in SAVES:
            if name == "ordered_tcn":
                early_pred = load_val(ep)
            else:
                early_pred = np.mean([np.load(dest/f"{name}-{seed}-{ep:g}.npy") for seed in SEEDS],axis=0,dtype=float)
            valid = fit_mask[:v1-lo]
            stats = cube(y[:v1-lo], early_pred, early_pred, w, months[:v1-lo], valid)
            candidates.append(float(correlation(stats,1).mean()))
        ep = SAVES[int(np.argmax(candidates))]
        selected = [validation_predictions(name,ep,seed,dest) for seed in SEEDS]
        raw = np.mean(selected,axis=0,dtype=float)
        cal = calibrator(raw,y,months,fit_mask)
        preds[name] = apply(raw,cal)
        raw_four[name] = raw if ep == 4 else np.mean([validation_predictions(name,4,seed,dest) for seed in SEEDS],axis=0,dtype=float)
        result["models"][name] = {
            "parameters": trainable(factory(meta["columns"])), "selected_epoch":ep,
            "checkpoint_monthly_scores":dict(zip(map(str,SAVES),candidates)),
            "later_validation":pooled_score(y[later],preds[name][later],w),
            "full_validation":pooled_score(y,preds[name],w),
            "later_fixed_epoch4_uncalibrated":pooled_score(y[later],raw_four[name][later],w),
            "later_seed_scores":[pooled_score(y[later],apply(v[later],cal),w) for v in selected]}
        print(name, result["models"][name], flush=True)
    for name in MODELS:
        for label, outputs in [("selected_calibrated",preds),("fixed_epoch4_uncalibrated",raw_four)]:
            daily = cube(y,outputs["ordered_tcn"],outputs[name],w,ts//86400,later)
            n = len(daily)
            starts = np.random.default_rng(8586).integers(n,size=(3000,(n+6)//7))
            draws = ((starts[:,:,None]+np.arange(7))%n).reshape(3000,-1)[:,:n]
            boot = daily[draws].sum(1)
            delta = correlation(daily.sum(0),0)-correlation(daily.sum(0),1)
            pair = correlation(boot,0)-correlation(boot,1)
            result["contrasts"][f"ordered_tcn_minus_{name}_{label}"] = [float(delta),*np.quantile(pair,[.025,.975]).tolist()]
    reference_epoch = json.loads((R / "frozen.json").read_text())["epoch"]
    assert result["models"]["ordered_tcn"]["selected_epoch"] == reference_epoch
    for control in MODELS:
        delta = result["models"]["ordered_tcn"]["later_validation"] - result["models"][control]["later_validation"]
        estimate = result["contrasts"][f"ordered_tcn_minus_{control}_selected_calibrated"][0]
        np.testing.assert_allclose(estimate, delta, atol=1e-8)
    (dest/"matched_controls.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination",type=Path)
    dest = parser.parse_args().destination
    dest.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    print("device",DEVICE,flush=True)
    for name in MODELS:
        for seed in SEEDS:
            fit(seed,name,dest)
    summarize(dest)
