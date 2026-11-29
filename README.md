# articles-Advances-in-Water-Resources-claude

**FlowCover** - where do split-conformal 7-day streamflow forecast intervals fail? Gauge-level and flow-state coverage on 120 USGS gauges (public NWIS daily discharge, 2000-2026).

## Run
```bash
pip install -e . pytest pytest-cov
python scripts/fetch_nwis.py            # 120 gauges listed in results/gauges.csv -> data/nwis/*.rdb (about 37 MB)
python -m flowcover.run --dir data/nwis --meta results/gauges.csv   # results/results.json + results/figs/f1..f7.png
pytest                                  # 9 tests on synthetic rdb data; fails below 90% line coverage (now 99.6%)
```

## Design
Per gauge: log10(Q+1) at day t+7 from the last three days, 7- and 30-day means, 3-day slope and the season; chronological 60/20/20 split; persistence, ridge, gradient boosting (best chosen on the calibration part); 90% split-conformal intervals in three variants (static, per flow state, rolling with the 7-day information delay). Coverage is reported per gauge, per flow state at the forecast origin, and on days whose outcome was above the 90th and 99th percentile of the training period.

## Result (run 2026-11-29, 120 gauges in 12 states, test = last 20% of each record)
- Marginal coverage 0.894 on average (gauge range 0.73-0.95); 6.7% of gauges below 0.85 with the static interval.
- Coverage by flow state at the forecast origin: 0.91 / 0.89 / 0.84 (low / middle / high) static; the flow-state quantile lifts the high state to 0.87 and lowers the low state to 0.89; rolling does not help the high state (0.85).
- Conditioning on the outcome: days above the training 90th percentile were covered 0.53 on average and above the 99th percentile 0.22. This is partly a selection effect of conditioning on the outcome, not a failure that a forecaster can see in advance; the flow-state figures are the actionable ones.
- A learned model does not clearly beat persistence at 7 days (mean MAE 0.172, 0.166, 0.176 for persistence, ridge, boosting; ridge best at 69 gauges).

## Limits
Gauges were the longest-record active gauges per state (many are regulated or large rivers, not reference basins); no precipitation or snow data; one horizon (7 days); one random seed; empirical, not process-based. Exploratory. Fit with a journal that expects process insight (such as Advances in Water Resources) is doubtful and must pass the venue-fit gate.
