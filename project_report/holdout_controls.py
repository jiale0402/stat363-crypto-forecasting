"""Freeze the published validation controls and compare them on the report's 12-asset Test."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from convolution_controls import (
    BUILD, CACHE, CUT, DEVICE, MODELS, R, SEEDS, SharedTCN, apply, calibrator, correlation,
    cube, info, inputs, labels, pooled_score, predict, validation_predictions,
)
from final_forward import supplement_panel


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def checkpoint_path(name, seed, epoch, controls):
    if name == "ordered_tcn":
        return BUILD / f"weights-{seed}-{epoch:g}.pt"
    return controls / f"{name}-{seed}-{epoch:g}.pt"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(controls, destination):
    # Reconstruct the original calibrations using only the previously selected checkpoint and
    # early Validation. Check all three score reconstructions against the saved Validation run.
    previous = read_json(controls / "matched_controls.json")
    bounds = info()["bounds"]
    lo, hi = bounds["validation"][0], bounds["test"][1]  # Both historical blocks are Validation.
    times = np.load(CACHE / "timestamps.npy", mmap_mode="r")[lo:hi]
    months = pd.to_datetime(times, unit="s", utc=True).strftime("%Y-%m").to_numpy()
    y = np.concatenate([labels("validation"), labels("test")])
    w = np.array(info()["weights"])
    earlier = times + 16*60 < CUT
    later = times >= CUT
    frozen = {}
    for name, recorded in previous["models"].items():
        epoch = recorded["selected_epoch"]
        raw = np.mean([validation_predictions(name, epoch, seed, controls) for seed in SEEDS],
                      axis=0, dtype=np.float64)
        cal = calibrator(raw, y, months, earlier)
        forecast = apply(raw, cal)
        np.testing.assert_allclose(pooled_score(y[later], forecast[later], w),
                                   recorded["later_validation"], rtol=0, atol=1e-8)
        np.testing.assert_allclose(pooled_score(y, forecast, w), recorded["full_validation"],
                                   rtol=0, atol=1e-8)
        if name == "ordered_tcn":
            original = read_json(R / "frozen.json")
            assert epoch == original["epoch"]
            for key, value in cal.items():
                np.testing.assert_allclose(value, original["new_calibration"][key], atol=1e-10)
        frozen[name] = {
            "epoch": epoch, "calibration": cal,
            "checkpoint_sha256": {str(seed): digest(checkpoint_path(name, seed, epoch, controls))
                                  for seed in SEEDS},
            "scaler_checkpoint_sha256": {str(seed): digest(checkpoint_path("ordered_tcn", seed, epoch, controls))
                                         for seed in SEEDS},
        }
    write_json(destination / "frozen_holdout_controls.json", frozen)
    print("All Validation scores reproduced. Checkpoints and calibrations frozen.", flush=True)


def forecasts(controls, frozen, panel, lo, columns):
    models = {"ordered_tcn": SharedTCN, **MODELS}
    times = torch.arange(len(panel) - lo, device=DEVICE)
    outputs = {}
    for name, factory in models.items():
        record = frozen[name]
        epoch = record["epoch"]
        members = []
        for seed in SEEDS:
            path = checkpoint_path(name, seed, epoch, controls)
            scaler_path = checkpoint_path("ordered_tcn", seed, epoch, controls)
            assert digest(path) == record["checkpoint_sha256"][str(seed)]
            assert digest(scaler_path) == record["scaler_checkpoint_sha256"][str(seed)]
            base = torch.load(scaler_path, map_location="cpu", weights_only=True)
            state = base["state"] if name == "ordered_tcn" else torch.load(path, map_location="cpu", weights_only=True)
            net = factory(columns).to(DEVICE)
            net.load_state_dict(state)
            tensor = inputs(panel, lo, len(panel), base["mean"].numpy(), base["scale"].numpy()).clamp_(-6, 6)
            members.append(predict(net, tensor, times, base["target_mean"].numpy(), base["target_scale"].numpy()))
        outputs[name] = apply(np.mean(members, axis=0, dtype=np.float64), record["calibration"])
        assert np.isfinite(outputs[name]).all()
    return outputs


def score(controls, destination, data, reference_file):
    frozen_file = destination / "frozen_holdout_controls.json"
    frozen = read_json(frozen_file)
    reference = read_json(reference_file)["reserved12"]
    timestamps, panel, lo, y = supplement_panel(data)
    meta = info()
    pred = forecasts(controls, frozen, panel, lo, meta["columns"])
    y[:, [1, 6]] = np.nan  # Same exclusions as the original report: Bitcoin and Ethereum.
    times = timestamps[lo:]
    active = np.isfinite(y).any(axis=1)
    days = times // 86400
    active_days = np.unique(days[active])
    n = len(active_days)
    assert n == reference["days"] and int(np.isfinite(y).sum()) == reference["rows"]
    assert np.all(np.diff(active_days) == 1)
    w = np.array(meta["weights"])
    scores = {name: pooled_score(y, p, w) for name, p in pred.items()}
    np.testing.assert_allclose(scores["ordered_tcn"], reference["TCN"], atol=1e-8, rtol=0)
    starts = np.random.default_rng(8586).integers(n, size=(3000, (n+6)//7))
    samples = ((starts[:, :, None] + np.arange(7)) % n).reshape(3000, -1)[:, :n]
    contrasts = {}
    for control in MODELS:
        daily = cube(y, pred["ordered_tcn"], pred[control], w, days, active)
        total = daily.sum(0)
        np.testing.assert_allclose([correlation(total, 0), correlation(total, 1)],
                                   [scores["ordered_tcn"], scores[control]], atol=1e-10, rtol=0)
        draws = daily[samples].sum(1)
        deltas = correlation(draws, 0) - correlation(draws, 1)
        contrasts["ordered_tcn_minus_" + control] = {
            "difference": scores["ordered_tcn"] - scores[control],
            "paired_95": np.quantile(deltas, [.025, .975]).tolist(),
        }
    result = {
        "set": "Test, reserved 12 assets", "eligible_targets": reference["rows"], "days": n,
        "first_scored_utc": str(pd.to_datetime(times[active][0], unit="s", utc=True)),
        "last_scored_utc": str(pd.to_datetime(times[active][-1], unit="s", utc=True)),
        "score": "pooled asset-weighted Pearson correlation after fixed Validation calibration",
        "resampling": "3,000 paired circular seven-day block draws, seed 8586",
        "freeze_manifest_sha256": digest(frozen_file), "models": scores, "contrasts": contrasts,
    }
    write_json(destination / "holdout_controls.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("freeze", "score"):
        part = sub.add_parser(action)
        part.add_argument("controls", type=Path)
        part.add_argument("destination", type=Path)
        if action == "score":
            part.add_argument("data", type=Path)
            part.add_argument("reference", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    if args.action == "freeze":
        freeze(args.controls, args.destination)
    else:
        score(args.controls, args.destination, args.data, args.reference)
