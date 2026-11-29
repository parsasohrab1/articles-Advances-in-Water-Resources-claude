"""Run the study on a directory of NWIS rdb files and write results/results.json and figures."""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import conformal as cf, data, features, models

ALPHA = 0.1
H = 7


def one_gauge(d: pd.DataFrame, seed: int = 0) -> dict | None:
    f = features.build(d, H)
    if len(f) < 1500:
        return None
    tr, ca, te = features.split(f)
    pr = models.predictions(tr, {"cal": ca, "test": te}, seed)
    y_ca, y_te = ca["target"].to_numpy(), te["target"].to_numpy()
    mae_te = {k: models.mae(y_te, v["test"]) for k, v in pr.items()}
    best = min(pr, key=lambda k: models.mae(y_ca, pr[k]["cal"]))
    p_ca, p_te = pr[best]["cal"], pr[best]["test"]
    r_ca, r_te = np.abs(y_ca - p_ca), np.abs(y_te - p_te)
    edges = cf.state_edges(tr["y0"].to_numpy(), 3)
    st_ca, st_te = cf.state(ca["y0"].to_numpy(), edges), cf.state(te["y0"].to_numpy(), edges)
    half = {"static": cf.static(r_ca, len(te), ALPHA), "flow_state": cf.mondrian(r_ca, st_ca, st_te, ALPHA),
            "rolling": cf.rolling_delayed(r_ca, r_te, lag=H, alpha=ALPHA)}
    hi = y_te >= np.quantile(tr["target"].to_numpy(), 0.9)
    ex = y_te >= np.quantile(tr["target"].to_numpy(), 0.99)
    out = {"n_test": int(len(te)), "n_high": int(hi.sum()), "n_extreme": int(ex.sum()), "best": best, "mae": mae_te,
           "cv_q": float(d["q_cfs"].std() / max(d["q_cfs"].mean(), 1e-9)), "methods": {}}
    for m, h in half.items():
        cov = r_te <= h
        out["methods"][m] = {"coverage": float(cov.mean()), "factor": float(10 ** np.mean(h)),
                             "cov_high": float(cov[hi].mean()) if hi.sum() >= 20 else None,
                             "cov_extreme": float(cov[ex].mean()) if ex.sum() >= 10 else None,
                             "cov_by_state": [float(cov[st_te == s].mean()) if (st_te == s).sum() > 0 else None for s in range(3)]}
    out["_series"] = (te, p_te, half["static"], hi)
    return out


def summarise(per: dict) -> dict:
    s = {"n_gauges": len(per)}
    for m in ("static", "flow_state", "rolling"):
        c = np.array([v["methods"][m]["coverage"] for v in per.values()])
        hi = np.array([v["methods"][m]["cov_high"] for v in per.values() if v["methods"][m]["cov_high"] is not None])
        ex = np.array([v["methods"][m]["cov_extreme"] for v in per.values() if v["methods"][m]["cov_extreme"] is not None])
        st = [np.array([v["methods"][m]["cov_by_state"][i] for v in per.values() if v["methods"][m]["cov_by_state"][i] is not None]) for i in range(3)]
        s[m] = {"mean_coverage": float(c.mean()), "min_coverage": float(c.min()), "share_below_0.85": float((c < 0.85).mean()),
                "n_gauges_high": int(len(hi)), "mean_cov_high": float(hi.mean()) if len(hi) else None,
                "share_high_below_0.85": float((hi < 0.85).mean()) if len(hi) else None,
                "n_gauges_extreme": int(len(ex)), "mean_cov_extreme": float(ex.mean()) if len(ex) else None,
                "mean_cov_by_state": [float(x.mean()) if len(x) else None for x in st],
                "mean_factor": float(np.mean([v["methods"][m]["factor"] for v in per.values()]))}
    s["mae_mean"] = {k: float(np.mean([v["mae"][k] for v in per.values()])) for k in ("persistence", "ridge", "gbm")}
    s["best_counts"] = pd.Series([v["best"] for v in per.values()]).value_counts().to_dict()
    return s


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="directory with <site>.rdb files from NWIS")
    ap.add_argument("--meta", default=None, help="CSV with site_no, dec_lat_va, dec_long_va, station_nm")
    ap.add_argument("--out", default="results/results.json")
    ap.add_argument("--figs", default="results/figs")
    a = ap.parse_args(argv)
    gauges = data.load_dir(a.dir)
    per = {k: r for k, r in ((k, one_gauge(d)) for k, d in gauges.items()) if r is not None}
    res = {"horizon_days": H, "alpha": ALPHA, "gauges_read": len(gauges), "summary": summarise(per),
           "per_gauge": {k: {kk: vv for kk, vv in v.items() if kk != "_series"} for k, v in per.items()}}
    meta = pd.read_csv(a.meta, dtype={"site_no": str}).set_index("site_no") if a.meta else None
    from . import figures
    figures.make_all(res, per, meta, a.figs)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
