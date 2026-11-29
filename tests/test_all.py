import json

import numpy as np
import pandas as pd
import pytest

from conftest import rdb_text
from flowcover import conformal as cf, data, features, models, run


def gauge():
    return data.clean(data.read_rdb(rdb_text()))


def test_read_rdb_parses_and_flags_ice():
    d = data.read_rdb(rdb_text(n_days=2000))
    assert d["q_cfs"].isna().sum() >= 1 and len(d) == 2000
    assert len(data.read_rdb("# only comment")) == 0


def test_clean_reindexes_and_logs():
    raw = data.read_rdb(rdb_text(n_days=1500))
    raw.loc[3, "q_cfs"] = -5
    c = data.clean(raw)
    assert c.index.is_monotonic_increasing and (c["y"].dropna() >= 0).all()
    assert c["y"].isna().sum() >= 1


def test_load_dir_filters_short_and_gappy(gauge_dir):
    g = data.load_dir(gauge_dir)
    assert set(g) == {"00000000", "00000001", "00000002"}
    assert data.load_dir(gauge_dir, min_years=100) == {}


def test_features_use_only_past_and_split_order():
    f = features.build(gauge(), 7)
    assert set(features.FEATURES) <= set(f.columns) and f.notna().all().all()
    d = gauge()
    t = f.index[100]
    assert np.isclose(f.loc[t, "target"], d["y"].loc[t + pd.Timedelta(days=7)])
    tr, ca, te = features.split(f)
    assert tr.index.max() < ca.index.min() <= ca.index.max() < te.index.min() and len(tr) + len(ca) + len(te) == len(f)


def test_conformal_functions():
    assert cf.quantile(np.arange(1, 11), 0.1) == 10
    with pytest.raises(ValueError):
        cf.quantile([], 0.1)
    assert cf.static([1, 2, 3], 4).shape == (4,)
    e = cf.state_edges(np.arange(100), 3)
    s = cf.state([5, 50, 95], e)
    assert list(s) == [0, 1, 2]
    rc = np.r_[np.full(40, 0.1), np.full(40, 1.0), [3.0]]
    stc = np.r_[np.zeros(40, int), np.ones(40, int), [2]]
    h = cf.mondrian(rc, stc, [0, 1, 2, 7], 0.1, min_n=30)
    assert h[0] < h[1] and h[2] == h[3]
    r = cf.rolling(np.ones(50), np.r_[np.ones(5), [9.0]], window=50)
    assert r.shape == (6,)
    d = cf.rolling_delayed(np.ones(50), np.r_[[9.0] * 3, np.ones(5)], lag=2, window=50)
    assert d[0] == d[1] == cf.quantile(np.ones(50), 0.1)
    big = cf.rolling_delayed(np.ones(20), np.r_[[9.0] * 30], lag=1, window=20, alpha=0.5)
    assert big[0] == 1.0 and big[-1] == 9.0


def test_models_predictions_and_mae():
    f = features.build(gauge(), 7)
    tr, ca, te = features.split(f)
    p = models.predictions(tr, {"cal": ca, "test": te})
    assert set(p) == {"persistence", "ridge", "gbm"} and len(p["gbm"]["test"]) == len(te)
    assert models.mae([1, 2], [1, 4]) == 1.0


def test_one_gauge_outputs():
    r = run.one_gauge(gauge())
    assert r["best"] in r["mae"] and set(r["methods"]) == {"static", "flow_state", "rolling"}
    assert all(0 <= m["coverage"] <= 1 for m in r["methods"].values())
    assert run.one_gauge(gauge().iloc[:1200]) is None


def test_main_writes_results_and_seven_figures(gauge_dir, meta_csv, tmp_path):
    out, figs = tmp_path / "r.json", tmp_path / "figs"
    run.main(["--dir", gauge_dir, "--meta", meta_csv, "--out", str(out), "--figs", str(figs)])
    res = json.load(open(out))
    assert res["summary"]["n_gauges"] == 3 and "static" in res["summary"]
    assert sorted(p.name for p in figs.iterdir()) == [f"f{i}.png" for i in range(1, 8)]


def test_main_without_meta(gauge_dir, tmp_path):
    run.main(["--dir", gauge_dir, "--out", str(tmp_path / "r.json"), "--figs", str(tmp_path / "f")])
    assert (tmp_path / "f" / "f1.png").exists()
