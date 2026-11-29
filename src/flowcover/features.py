"""Features at day t for the log10 discharge at day t+h. Only values up to day t are used."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["y0", "y1", "y2", "m7", "m30", "slope3", "sin", "cos"]


def build(d: pd.DataFrame, h: int = 7) -> pd.DataFrame:
    y = d["y"].interpolate(limit=3)
    f = pd.DataFrame(index=d.index)
    f["y0"], f["y1"], f["y2"] = y, y.shift(1), y.shift(2)
    f["m7"], f["m30"] = y.rolling(7).mean(), y.rolling(30).mean()
    f["slope3"] = y - y.shift(3)
    doy = d.index.dayofyear.to_numpy()
    f["sin"], f["cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    f["target"] = d["y"].shift(-h)
    f["target_q"] = d["q_cfs"].shift(-h)
    return f.dropna()


def split(f: pd.DataFrame, fracs=(0.6, 0.8)):
    """Chronological 60/20/20 split on day number."""
    n = len(f)
    a, b = int(fracs[0] * n), int(fracs[1] * n)
    return f.iloc[:a], f.iloc[a:b], f.iloc[b:]
