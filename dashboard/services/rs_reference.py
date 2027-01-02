"""One public, display-only RS snapshot. Never copy arbitrary upstream columns."""
from __future__ import annotations

import csv
import io
import json
import logging
from datetime import date, datetime
from zoneinfo import ZoneInfo

import rs_snapshot

LOG = logging.getLogger(__name__)
PERCENTILES = ("Percentile", "1M_RS_Percentile", "3M_RS_Percentile", "6M_RS_Percentile")


def _score(value: str) -> int | None:
    if value == "":
        return None
    number = int(value)
    if not 0 <= number <= 99:
        raise ValueError("Invalid RS percentile")
    return number


def _rows(sha: str, file: str, name: str, count: int):
    reader = csv.DictReader(io.StringIO(rs_snapshot.read_rs_file(sha, file)), strict=True)
    seen = set()
    for row in reader:
        key = (row[name] or "").strip()
        if not key or key.casefold() in seen or None in row or None in row.values():
            raise ValueError("Invalid RS row")
        seen.add(key.casefold())
        yield key, row
    if len(seen) != count:
        raise ValueError("Incomplete RS file")


def _reference(sha: str | None = None) -> dict:
    sha = sha or rs_snapshot.resolve_rs_commit()
    source = json.loads(rs_snapshot.read_rs_file(sha, "rs_meta.json"))
    session = date.fromisoformat(source["market_session"])
    generated = datetime.fromisoformat(source["generated_at"])
    if (source["schema_version"] != 1 or not generated.tzinfo
            or session > generated.astimezone(ZoneInfo("America/New_York")).date()
            or any(type(source[k]) is not int or source[k] <= 0 for k in ("stock_count", "industry_count"))):
        raise ValueError("Invalid RS manifest")
    meta = dict(schema_version=1, market_session=session.isoformat(), generated_at=generated.isoformat(),
                stock_count=source["stock_count"], industry_count=source["industry_count"])
    stocks = [
        [code.upper(), *(_score(row[k]) for k in PERCENTILES), row["Industry"].strip()]
        for code, row in _rows(sha, "rs_stocks.csv", "Ticker", meta["stock_count"])
    ]
    try:
        industries = [
            [name, _score(row["Percentile"]), [t.strip().upper() for t in row["Tickers"].split(",") if t.strip()]]
            for name, row in _rows(sha, "rs_industries.csv", "Industry", meta["industry_count"])
        ]
    except (OSError, ValueError, KeyError, TypeError, csv.Error, rs_snapshot.RSSnapshotError) as exc:
        LOG.warning("Industry RS unavailable (%s)", type(exc).__name__)
        industries = None
    return dict(meta=meta, stocks=stocks, industries=industries)


def build_reference() -> dict:
    try:
        return _reference()
    except Exception as exc:
        # The independent Pool, Watch and frozen Daily must remain usable offline.
        LOG.warning("RS reference unavailable (%s)", type(exc).__name__)
        return {"available": False}
