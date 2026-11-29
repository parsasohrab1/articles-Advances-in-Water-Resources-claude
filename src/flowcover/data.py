"""USGS NWIS daily-value (rdb) reader and cleaning. Public data: https://waterservices.usgs.gov (daily mean discharge, 00060)."""
from __future__ import annotations

import io
import os

import numpy as np
import pandas as pd

NWIS_URL = ("https://waterservices.usgs.gov/nwis/dv/?format=rdb&sites={site}&parameterCd=00060&statCd=00003"
            "&startDT={start}&endDT={end}")


def read_rdb(text: str) -> pd.DataFrame:
    """Parse one NWIS rdb response into columns date, q_cfs (numeric daily mean discharge) and code."""
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    if len(lines) < 3:
        return pd.DataFrame(columns=["date", "q_cfs", "code"])
    df = pd.read_csv(io.StringIO("\n".join([lines[0]] + lines[2:])), sep="\t", dtype=str)
    vcol = [c for c in df.columns if c.endswith("_00060_00003")][0]
    ccol = vcol + "_cd"
    out = pd.DataFrame({"date": pd.to_datetime(df["datetime"]), "q_cfs": pd.to_numeric(df[vcol], errors="coerce"), "code": df[ccol]})
    return out


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Keep approved or provisional numeric values >= 0 on a complete daily index (gaps stay NaN) and add log10(q+1)."""
    d = df.dropna(subset=["q_cfs"]).copy()
    d = d[d["q_cfs"] >= 0].drop_duplicates("date").set_index("date").sort_index()
    full = pd.date_range(d.index.min(), d.index.max(), freq="D")
    d = d.reindex(full)
    d["y"] = np.log10(d["q_cfs"] + 1.0)
    return d[["q_cfs", "y"]]


def load_dir(path: str, min_years: float = 15.0, max_gap_share: float = 0.02) -> dict[str, pd.DataFrame]:
    """Read every <site>.rdb file of a directory; drop gauges with too short a record or too many gaps."""
    out = {}
    for f in sorted(os.listdir(path)):
        if not f.endswith(".rdb"):
            continue
        d = clean(read_rdb(open(os.path.join(path, f)).read()))
        if len(d) < 365 * min_years or d["y"].isna().mean() > max_gap_share:
            continue
        out[f[:-4]] = d
    return out
