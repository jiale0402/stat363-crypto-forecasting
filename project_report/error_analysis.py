"""Diagnose the frozen models on the retrospective holdout using validation cut points."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "split_benchmark"))
from data import CACHE, ROOT, features, info, labels


def score(y, p, w):
    a = y - np.average(y, weights=w)
    b = p - np.average(p, weights=w)
    return float(np.sum(w*a*b) / np.sqrt(np.sum(w*a*a) * np.sum(w*b*b)))


def analyze(dest):
    meta = info()
    a, b = meta["bounds"]["test"]
    clock = np.load(CACHE / "timestamps.npy", mmap_mode="r")
    targets = labels("test")
    times, ids = np.nonzero(np.isfinite(targets))
    pos = a + times
    ts = clock[pos]
    y = targets[times, ids]
    w = np.asarray(meta["weights"])[ids]
    trees = np.column_stack([np.load(CACHE / f"gaba-test-{j:02}.npy") for j in range(14)])
    g = trees[times, ids]
    with np.load(HERE.parent / "tcn_followup/result/revised_test_predictions.npz") as new:
        assert np.array_equal(clock[a:b], new["timestamp"]) and np.array_equal(np.arange(14), new["asset_id"])
        p, blend = (new[k][times, ids] for k in ("TCN", "blend"))
    val = labels("validation")
    x = features()
    a, b = meta["bounds"]["validation"]
    regime = np.full(len(ts), -1, dtype=np.int8)
    tail = np.zeros(len(ts), dtype=bool)
    cutpoints, cases = [], []
    for j, name in enumerate(meta["names"]):
        col = meta["columns"].index(f"return_60_excess_coin{j}")
        eligible = np.isfinite(val[:, j])
        cutoff = np.nanquantile(np.abs(x[a:b, col][eligible]), .8)
        target_cutoff = np.quantile(np.abs(val[:, j][eligible]), .99)
        row = np.flatnonzero(ids == j)
        move = np.abs(x[pos[row], col])
        regime[row] = np.where(np.isfinite(move), (move > cutoff).astype(int), -1)
        tail[row] = np.abs(y[row]) > target_cutoff
        cutpoints.append([name, cutoff, target_cutoff])
        if j in (1, 4):
            err = np.abs(p[row] - y[row])
            bad = err >= np.quantile(err, .99)
            i = row[bad][np.argmin(np.abs(err[bad] - np.median(err[bad])))]
            cases.append([name, str(pd.to_datetime(ts[i], unit="s", utc=True)), *[float(v[i])*1e4 for v in (y, g, p, blend)]])
    groups = [("all", np.ones(len(ts), bool)), ("ordinary prior move", regime == 0),
              ("large prior move", regime == 1), ("missing prior move", regime == -1),
              ("ordinary realized target", ~tail), ("extreme realized target", tail)]
    groups += [(n, ids == j) for j, n in enumerate(meta["names"])]
    rows = []
    for model, pred in (("zero", np.zeros_like(p)), ("GABA", g), ("TCN", p), ("blend", blend)):
        e = (y - pred) * 1e4
        sse = np.sum(w*e**2)
        for name, selected in groups:
            m = selected
            if not m.any():
                continue
            rows.append([model, name, int(m.sum()), score(y[m], pred[m], w[m]) if model != "zero" else np.nan,
                         np.average(np.abs(e[m]), weights=w[m]), np.sqrt(np.average(e[m]**2, weights=w[m])),
                         np.sum(w[m]*e[m]**2)/sse])
    phase = (ts // 60) % 16
    nonoverlap = []
    for offset in range(16):
        m = phase == offset
        nonoverlap.append(score(y[m], blend[m], w[m]) - score(y[m], g[m], w[m]))
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["model","group","rows","r","mae_bp","rmse_bp","sse_share"]).to_csv(dest/"error_groups.csv", index=False)
    pd.DataFrame(cases, columns=["asset","utc","target_bp","gaba_bp","tcn_bp","blend_bp"]).to_csv(dest/"illustrative_errors.csv", index=False)
    pd.DataFrame(cutpoints, columns=["asset","hourly_move_p80","absolute_target_p99"]).to_csv(dest/"validation_thresholds.csv", index=False)
    (dest/"nonoverlap.json").write_text(json.dumps(nonoverlap, indent=2))


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
