# Static Breakout Review Dashboard

The GitHub Pages dashboard is a static, browser-based review workspace for
Pool, Exit Watch and Structure. The three views share navigation and data loading
but retain independent review state. Python projection and publication remain
authoritative; browser code does not implement the BF strategy.

## Build and preview

From the repository root in `quant_env`:

```bash
python dashboard/build_static.py --output /tmp/yfinance-dashboard-site
python -m http.server 8000 --directory /tmp/yfinance-dashboard-site
```

Open `http://localhost:8000/`. The legacy `pool-exit-watch.html` URL
forwards to the unified dashboard; `index.html#exit` and
`index.html#structure` go directly to the corresponding view.

## Verify

```bash
python dashboard/self_check.py --csv us/breakout_follow_pool.csv --midweek-csv us/breakout_follow_pool_midweek.csv
python -m pytest dashboard/tests -q
node dashboard/tests/review_ui_contract.cjs
```

The Pages workflow also runs desktop and mobile Chromium smoke tests against
the generated static site.

See the [authoritative interaction and review-flow specification](../doc/STATIC_REVIEW_DASHBOARD_SPEC.md)
for the design, data ownership, navigation behavior, and acceptance criteria.
