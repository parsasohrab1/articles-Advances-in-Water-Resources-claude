"""Forecasters of log10 discharge h days ahead: persistence, ridge and gradient boosting, fitted per gauge."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from .features import FEATURES


def predictions(tr, frames: dict, seed: int = 0) -> dict[str, dict[str, np.ndarray]]:
    """Fit on tr; return {model: {frame_name: prediction}} for each frame in frames."""
    X, y = tr[FEATURES].to_numpy(), tr["target"].to_numpy()
    ridge = Ridge(alpha=1.0).fit(X, y)
    gbm = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08, random_state=seed).fit(X, y)
    out = {"persistence": {}, "ridge": {}, "gbm": {}}
    for k, f in frames.items():
        out["persistence"][k] = f["y0"].to_numpy()
        out["ridge"][k] = ridge.predict(f[FEATURES].to_numpy())
        out["gbm"][k] = gbm.predict(f[FEATURES].to_numpy())
    return out


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))
