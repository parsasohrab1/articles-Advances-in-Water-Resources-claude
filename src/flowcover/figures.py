"""Figures; all values come from the results dictionary or the gauge series."""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

B, O, G, GR = "#1f6f8b", "#c2703d", "#999999", "#6a994e"


def _save(fig, d, n):
    fig.tight_layout()
    fig.savefig(os.path.join(d, n + ".png"), dpi=130)
    plt.close(fig)


def make_all(res: dict, per: dict, meta, outdir: str) -> list[str]:
    os.makedirs(outdir, exist_ok=True)
    pg, S = res["per_gauge"], res["summary"]
    sites = list(pg)
    cov = np.array([pg[k]["methods"]["static"]["coverage"] for k in sites])
    # 1 map of coverage (lon/lat scatter, no basemap)
    fig = plt.figure(figsize=(6.4, 3.6))
    ax = fig.gca()
    if meta is not None:
        m = meta.reindex(sites)
        sc = ax.scatter(m["dec_long_va"].astype(float), m["dec_lat_va"].astype(float), c=cov, cmap="RdYlBu", vmin=.75, vmax=1, s=22)
        fig.colorbar(sc, label="Coverage (target 0.90)")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
    else:
        ax.hist(cov, bins=20, color=B)
    ax.set_title("Marginal coverage of the 7-day interval at each gauge", fontsize=10)
    _save(fig, outdir, "f1")
    # 2 example hydrograph
    k = max(per, key=lambda x: per[x]["n_high"])
    te, p, h, hi = per[k]["_series"]
    n = min(400, len(te))
    fig = plt.figure(figsize=(6.4, 3.4))
    ax = fig.gca()
    ax.plot(te.index[:n], te["target"].to_numpy()[:n], color="k", lw=.8, label="Observed")
    ax.fill_between(te.index[:n], (p - h)[:n], (p + h)[:n], alpha=.25, color=B, label="90% interval")
    ax.plot(te.index[:n][hi[:n]], te["target"].to_numpy()[:n][hi[:n]], ".", color=O, label="High-flow days")
    ax.set_ylabel("log10 (Q + 1), cfs")
    ax.legend(fontsize=8)
    ax.set_title(f"USGS {k}: forecast and interval, first {n} test days", fontsize=10)
    fig.autofmt_xdate()
    _save(fig, outdir, "f2")
    # 3 MAE distribution by model
    fig = plt.figure(figsize=(6.4, 3.4))
    ax = fig.gca()
    ax.boxplot([[pg[s]["mae"][m] for s in sites] for m in ("persistence", "ridge", "gbm")], tick_labels=["Persistence", "Ridge", "Gradient boosting"])
    ax.set_ylabel("MAE of log10 (Q + 1) across gauges")
    ax.set_title("7-day forecast error by model", fontsize=10)
    _save(fig, outdir, "f3")
    # 4 coverage histogram static
    fig = plt.figure(figsize=(6.4, 3.4))
    ax = fig.gca()
    ax.hist(cov, bins=20, color=B)
    ax.axvline(.9, color="r", ls="--")
    ax.set_xlabel("Coverage per gauge (static interval)")
    ax.set_ylabel("Gauges")
    ax.set_title("Gauge-level coverage of the static interval", fontsize=10)
    _save(fig, outdir, "f4")
    # 5 coverage by flow state
    fig = plt.figure(figsize=(6.4, 3.4))
    ax = fig.gca()
    for j, (m, lab, c) in enumerate([("static", "Static", G), ("flow_state", "Flow-state quantile", B), ("rolling", "Rolling", O)]):
        ax.bar(np.arange(3) + j * .27, [x or 0 for x in S[m]["mean_cov_by_state"]], .25, color=c, label=lab)
    ax.axhline(.9, color="r", ls="--", lw=.8)
    ax.set_xticks(np.arange(3) + .27)
    ax.set_xticklabels(["Low flow", "Middle flow", "High flow"])
    ax.set_ylabel("Mean coverage over gauges")
    ax.set_ylim(.6, 1)
    ax.legend(fontsize=8)
    ax.set_title("Coverage by flow state at the forecast origin", fontsize=10)
    _save(fig, outdir, "f5")
    # 6 coverage vs flashiness
    fig = plt.figure(figsize=(6.4, 3.4))
    ax = fig.gca()
    ax.scatter([pg[s]["cv_q"] for s in sites], cov, s=14, color=B)
    ax.axhline(.9, color="r", ls="--", lw=.8)
    ax.set_xscale("log")
    ax.set_xlabel("Coefficient of variation of daily discharge")
    ax.set_ylabel("Coverage (static)")
    ax.set_title("Coverage against flow variability", fontsize=10)
    _save(fig, outdir, "f6")
    # 7 high-flow and extreme coverage
    fig = plt.figure(figsize=(6.4, 3.4))
    ax = fig.gca()
    for j, (m, lab, c) in enumerate([("static", "Static", G), ("flow_state", "Flow-state quantile", B), ("rolling", "Rolling", O)]):
        ax.bar([0 + j * .27, 1 + j * .27], [S[m]["mean_cov_high"] or 0, S[m]["mean_cov_extreme"] or 0], .25, color=c, label=lab)
    ax.axhline(.9, color="r", ls="--", lw=.8)
    ax.set_xticks([.27, 1.27])
    ax.set_xticklabels(["Days above the 90th percentile", "Days above the 99th percentile"])
    ax.set_ylabel("Mean coverage over gauges")
    ax.legend(fontsize=8)
    ax.set_title("Coverage on high and extreme flow days", fontsize=10)
    _save(fig, outdir, "f7")
    return [f"f{i}" for i in range(1, 8)]
