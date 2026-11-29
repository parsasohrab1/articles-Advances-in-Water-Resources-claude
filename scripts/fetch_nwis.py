"""Download the daily discharge of the gauges listed in results/gauges.csv from USGS NWIS (public, no key needed)."""
import csv
import os
import sys
import urllib.request

URL = ("https://waterservices.usgs.gov/nwis/dv/?format=rdb&sites={s}&parameterCd=00060&statCd=00003"
       "&startDT=2000-01-01&endDT=2026-11-25")


def main(out_dir: str = "data/nwis", gauges: str = "results/gauges.csv") -> None:
    os.makedirs(out_dir, exist_ok=True)
    for row in csv.DictReader(open(gauges)):
        p = os.path.join(out_dir, row["site_no"] + ".rdb")
        if os.path.exists(p):
            continue
        with urllib.request.urlopen(URL.format(s=row["site_no"]), timeout=90) as r:
            open(p, "wb").write(r.read())


if __name__ == "__main__":
    main(*sys.argv[1:])
