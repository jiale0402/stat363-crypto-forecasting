"""Prepare aligned minute features and separate label matrices from the frozen split."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from feature_definition import market_features

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / 'cache'
FOLDS = ('train', 'validation', 'test')


def setup(partitions, details):
    periods = json.loads((partitions / 'manifest.json').read_text())['periods']
    assets = pd.read_csv(details).sort_values('Asset_ID')
    assert assets.Asset_ID.tolist() == list(range(14))
    clock = np.arange(periods[0]['start'], periods[-1]['end'] + 60, 60, dtype=np.int64)
    bounds = {}
    prices = np.full((len(clock), 14), np.nan)
    for item in periods:
        name = item['name']
        lo, hi = np.searchsorted(clock, [item['start'], item['end'] + 60]).tolist()
        bounds[name] = [lo, hi]
        # Keep original target precision for scoring.
        labels = np.full((hi - lo, 14), np.nan)
        for df in pd.read_csv(partitions / item['filename'], chunksize=400000,
                              usecols=['timestamp', 'Asset_ID', 'Close', 'Target']):
            idx = ((df.timestamp.to_numpy() - clock[0]) // 60).astype('int64')
            ids = df.Asset_ID.to_numpy()
            prices[idx, ids] = df.Close.to_numpy()
            labels[idx - lo, ids] = df.Target.to_numpy()
        assert np.isfinite(labels).sum() == item['labeled_rows']
        np.save(CACHE / f'{name}_target.npy', labels)
        print(name, item['labeled_rows'], 'labels', flush=True)
    out = np.lib.format.open_memmap(CACHE / 'features.npy', mode='w+',
                                    dtype='float32', shape=(len(clock), 174))
    for start in range(0, len(clock), 36000):
        stop = min(start + 36000, len(clock))
        warm = max(0, start - 1000)
        frame = market_features(pd.DataFrame(prices[warm:stop]))
        out[start:stop] = frame.iloc[start - warm:].to_numpy()
    out.flush()
    np.save(CACHE / 'timestamps.npy', clock)
    meta = dict(bounds=bounds, weights=assets.Weight.tolist(), names=assets.Asset_Name.tolist(),
                columns=list(frame.columns), rows={i['name']:i['labeled_rows'] for i in periods})
    (CACHE / 'data.json').write_text(json.dumps(meta, indent=2))
    print('Ready', out.shape, flush=True)


def info():
    return json.loads((CACHE / 'data.json').read_text())


def features():
    return np.load(CACHE / 'features.npy', mmap_mode='r')


def labels(name):
    return np.load(CACHE / f'{name}_target.npy', mmap_mode='r')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('split', type=Path)
    p.add_argument('asset_details', type=Path)
    a = p.parse_args()
    CACHE.mkdir(exist_ok=True)
    setup(a.split, a.asset_details)
