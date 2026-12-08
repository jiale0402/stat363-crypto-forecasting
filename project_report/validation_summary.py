"""Pool all model-development dates into one Validation score. Test is scored separately."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from final_forward import shuffle_history
from evaluate import R, apply, correlation, cube, load_val, matrices
from revised import SharedTCN, BUILD, SEEDS, DEVICE, inputs, features, info
from data import CACHE


def score_validation(destination):
    settings = json.loads((R / "frozen.json").read_text())
    meta = info()
    per_coin_share = json.loads((CACHE / "frozen.json").read_text())["tcn_weight"]
    development = []
    order_days = []
    count = 0
    for block in ("validation", "test"):  # Historical cache names for two development blocks.
        ts, y, gaba, per_coin, w = matrices(block)
        if block == "validation":
            raw = load_val(settings["epoch"])
        else:
            with np.load(R / "revised_test_predictions.npz") as f:
                np.testing.assert_array_equal(ts, f["timestamp"])
                raw = f["raw_TCN"].astype(float)
        full = apply(raw, settings["new_calibration"])
        dates = ts // 86400
        eligible = np.ones(len(ts), dtype=bool)
        base = cube(y, gaba, per_coin, w, dates, eligible).sum(axis=0)
        shared = cube(y, gaba, full, w, dates, eligible).sum(axis=0)
        plain = cube(y, gaba, raw, w, dates, eligible).sum(axis=0)
        calibrated = apply(per_coin, settings["old_calibration"])
        scaled = cube(y, gaba, calibrated, w, dates, eligible).sum(axis=0)
        development.append([base, shared, plain, scaled])
        count += int(np.isfinite(y).sum())
        lo, hi = meta["bounds"][block]
        shuffled = []
        for seed in SEEDS:
            ckpt = torch.load(BUILD / f'weights-{seed}-{settings["epoch"]:g}.pt', map_location='cpu', weights_only=True)
            x = inputs(features(), lo, hi, ckpt["mean"].numpy(), ckpt["scale"].numpy()).clamp_(-6, 6)
            net = SharedTCN(meta["columns"]).to(DEVICE)
            net.load_state_dict(ckpt["state"])
            shuffled.append(shuffle_history(net, x, hi-lo, ckpt))
        disturbed = apply(np.mean(shuffled, axis=0, dtype="float64"), settings["new_calibration"])
        comparison = cube(y, full, disturbed, w, dates, eligible)
        order_days.append(pd.DataFrame(comparison, index=np.unique(dates)))
    base, shared, plain, scaled = np.sum(development, axis=0)
    scores = {name: float(correlation(moment, weight)) for name, moment, weight in (
        ("GABA", base, 0), ("per_coin", base, 1), ("per_coin_blend", base, per_coin_share),
        ("cross_coin", shared, 1), ("cross_coin_blend", shared, settings["tcn_weight"]),
        ("cross_coin_raw", plain, 1), ("per_coin_calibrated", scaled, 1))}
    daily = pd.concat(order_days).groupby(level=0).sum().sort_index().to_numpy()
    ordered, shuffled = (float(correlation(daily.sum(0), weight)) for weight in [0, 1])
    np.testing.assert_allclose(ordered, scores["cross_coin"], atol=1e-10)
    n = len(daily)
    starts = np.random.default_rng(8586).integers(n, size=(3000, (n+6)//7))
    draw = ((starts[:, :, None] + np.arange(7)) % n).reshape(3000, -1)[:, :n]
    replicas = daily[draw].sum(axis=1)
    interval = np.quantile(correlation(replicas, 0)-correlation(replicas, 1), [.025, .975])
    result = {"rows":count, "scores":scores, "order_check":{"ordered":ordered,"shuffled":shuffled,
              "difference":ordered-shuffled,"paired_95":interval.tolist()}}
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "validation_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    torch.set_num_threads(1)
    score_validation(parser.parse_args().destination)
