"""Refit all seven published-style GABA folds per asset inside the training segment."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import lightgbm as lgb
import numpy as np

from data import CACHE, ROOT, features, info, labels
from tree_params import TREE_PARAMS

TREE_DIR = ROOT / 'trees'


def fit(job):
    coin, fold = job
    model_file = TREE_DIR / f'{coin:02}-{fold}.txt'
    if model_file.exists():
        return
    start = monotonic()
    y = labels('train')[:, coin]
    x = features()
    valid = np.flatnonzero(np.isfinite(y))
    width = len(valid) // 7
    inner = valid[fold * width:(fold + 1) * width if fold < 6 else None]
    fit_idx = valid[(valid < inner[0] - 3750) | (valid > inner[-1] + 3750)]
    params = dict(TREE_PARAMS, num_threads=4)
    training = lgb.Dataset(x[fit_idx], label=y[fit_idx])
    check = lgb.Dataset(x[inner], label=y[inner], reference=training)
    model = lgb.train(params, training, num_boost_round=5000, valid_sets=[check],
                      callbacks=[lgb.early_stopping(50,verbose=False), lgb.log_evaluation(0)])
    tmp = model_file.with_suffix('.partial')
    model.save_model(str(tmp), num_iteration=model.best_iteration)
    os.replace(tmp, model_file)
    print('Fit asset', coin, 'fold', fold, 'trees', model.best_iteration,
          'seconds', round(monotonic()-start,1), flush=True)


def predict(job):
    coin, block = job
    path = CACHE / f'gaba-{block}-{coin:02}.npy'
    if path.exists():
        return
    x = features()
    lo, hi = info()['bounds'][block]
    models = [lgb.Booster(model_file=str(TREE_DIR / f'{coin:02}-{f}.txt')) for f in range(7)]
    pred = np.empty(hi - lo, dtype=np.float32)
    for start in range(lo, hi, 32768):
        stop = min(start + 32768, hi)
        batch = np.asarray(x[start:stop])
        values = [m.predict(batch, num_threads=4) for m in models]
        pred[start-lo:stop-lo] = np.median(values, axis=0)
    temp = path.with_suffix('.partial.npy')
    np.save(temp, pred)
    os.replace(temp, path)
    print('Predicted', block, 'asset', coin, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['fit', 'validation', 'test'])
    a = p.parse_args()
    TREE_DIR.mkdir(exist_ok=True)
    if a.stage == 'test' and not (CACHE / 'frozen.json').exists():
        raise ValueError('Freeze validation selection before test inference.')
    order = [1,6,0,3,4,2,7,8,9,10,11,12,13,5]
    with ProcessPoolExecutor(max_workers=2) as pool:
        if a.stage == 'fit':
            list(pool.map(fit, [(j,f) for j in order for f in range(7)]))
        else:
            list(pool.map(predict, [(j,a.stage) for j in order]))
