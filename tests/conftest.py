import numpy as np
import pandas as pd
import pytest


def rdb_text(n_days=6000, seed=0, site="00000001", gaps=True):
    """Synthetic NWIS rdb text (tests only): seasonal log-AR discharge with storm spikes."""
    rng = np.random.default_rng(seed)
    t = pd.date_range("2005-01-01", periods=n_days, freq="D")
    y = np.zeros(n_days)
    for i in range(1, n_days):
        y[i] = 0.9 * y[i - 1] + rng.normal(0, 0.12) + (rng.random() < 0.01) * rng.exponential(1.0)
    q = 100 * 10 ** (y + 0.3 * np.sin(2 * np.pi * t.dayofyear / 365.25))
    lines = ["# header comment", "agency_cd\tsite_no\tdatetime\t1_00060_00003\t1_00060_00003_cd", "5s\t15s\t20d\t14n\t10s"]
    for i, (d, v) in enumerate(zip(t, q)):
        val = "Ice" if (gaps and i % 977 == 5) else f"{v:.2f}"
        lines.append(f"USGS\t{site}\t{d:%Y-%m-%d}\t{val}\tA")
    return "\n".join(lines)


@pytest.fixture
def gauge_dir(tmp_path):
    for i in range(3):
        (tmp_path / f"0000000{i}.rdb").write_text(rdb_text(seed=i, site=f"0000000{i}"))
    (tmp_path / "short.rdb").write_text(rdb_text(n_days=800, seed=9))
    (tmp_path / "ignore.txt").write_text("x")
    return str(tmp_path)


@pytest.fixture
def meta_csv(tmp_path, gauge_dir):
    p = tmp_path / "meta.csv"
    pd.DataFrame({"site_no": ["00000000", "00000001", "00000002"], "dec_lat_va": [40.0, 41.0, 42.0], "dec_long_va": [-100.0, -99.0, -98.0],
                  "station_nm": ["a", "b", "c"]}).to_csv(p, index=False)
    return str(p)
