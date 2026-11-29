"""Split-conformal half-widths: static, flow-state (Mondrian) and rolling."""
from __future__ import annotations

import numpy as np


def quantile(scores, alpha: float = 0.1) -> float:
    s = np.sort(np.asarray(scores, float))
    if len(s) == 0:
        raise ValueError("no calibration scores")
    return float(s[min(int(np.ceil((len(s) + 1) * (1 - alpha))), len(s)) - 1])


def static(res_cal, n: int, alpha: float = 0.1) -> np.ndarray:
    return np.full(n, quantile(res_cal, alpha))


def state_edges(y_train, k: int = 3) -> np.ndarray:
    """Interior quantile edges of the training flow, defining k flow states (low, mid, high ...)."""
    return np.quantile(np.asarray(y_train, float), np.linspace(0, 1, k + 1)[1:-1])


def state(y, edges) -> np.ndarray:
    return np.searchsorted(edges, np.asarray(y, float))


def mondrian(res_cal, st_cal, st_te, alpha: float = 0.1, min_n: int = 30) -> np.ndarray:
    """Per-state quantile; a state with fewer than min_n calibration points falls back to the pooled quantile."""
    res_cal, st_cal, st_te = np.asarray(res_cal, float), np.asarray(st_cal), np.asarray(st_te)
    pooled = quantile(res_cal, alpha)
    q = {s: (quantile(res_cal[st_cal == s], alpha) if (st_cal == s).sum() >= min_n else pooled) for s in np.unique(st_cal)}
    return np.array([q.get(s, pooled) for s in st_te])


def rolling(res_cal, res_te, window: int = 365, alpha: float = 0.1) -> np.ndarray:
    """Half-width of test day i from the latest `window` residuals known at that time. The residual of a day
    is known only h days later, so it is added to the pool with that delay (here via `lag` rows)."""
    return _rolling(res_cal, res_te, window, alpha, 0)


def _rolling(res_cal, res_te, window, alpha, lag) -> np.ndarray:
    pool = list(np.asarray(res_cal, float))
    r = np.asarray(res_te, float)
    out = np.empty(len(r))
    for i in range(len(r)):
        if i - lag >= 0:
            pool.append(float(r[i - lag]))
        out[i] = quantile(np.array(pool[-window:]), alpha)
    return out


def rolling_delayed(res_cal, res_te, lag: int = 7, window: int = 365, alpha: float = 0.1) -> np.ndarray:
    """Like rolling, but a residual enters the pool only `lag` days after its forecast day (the observation is not yet available)."""
    return _rolling(res_cal, res_te, window, alpha, lag)
