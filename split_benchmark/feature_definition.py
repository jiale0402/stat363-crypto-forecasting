import numpy as np
import pandas as pd

LAGS = (60, 300, 900)

def market_features(close):
    close = close.where(np.isfinite(close) & (close > 0)).ffill(limit=100)
    blocks = []
    for lag in LAGS:
        families = {
            "relmean": np.log(close / close.rolling(lag, min_periods=lag).mean()),
            "return": np.log(close / close.shift(lag)),
        }
        for family, values in families.items():
            name = f"{family}_{lag}"
            market = values.mean(axis=1, skipna=True)
            blocks.extend([values.add_prefix(name + "_coin"),
                           market.rename(name + "_market"),
                           values.sub(market, axis=0).add_prefix(name + "_excess_coin")])
    return pd.concat(blocks, axis=1).astype("float32")
