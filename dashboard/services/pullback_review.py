"""Read only published facts. No strategy or admission logic lives here."""
from datetime import date, timedelta
import logging
import math
import subprocess

import numpy as np
import pandas as pd

from bf_pullback_daily_store import POOLS, daily_tape, history, pool_ref
from bf_snapshot import monday_of_week
from pool_exit_watch_store import pool_version

LOG = logging.getLogger(__name__)


def _close(frame, day):
    series = frame.Close.astype(float).copy()
    series.index = pd.DatetimeIndex(series.index).date
    if not series.index.is_monotonic_increasing or series.index.has_duplicates:
        raise ValueError("Ambiguous session")
    return series.loc[series.index <= day].tail(258)


def relative_highs(tape, codes, day):
    """Match the exact S&P sessions. Never shorten the 252-session window."""
    if "^GSPC" not in tape:
        return {}
    benchmark = _close(tape["^GSPC"], day)
    if len(benchmark) < 253 or benchmark.index[-1] != day:
        return {}
    result = {}
    for code in codes:
        if code not in tape:
            continue
        try:
            close = _close(tape[code], day).reindex(benchmark.index)
            line = (close / benchmark).where((close > 0) & (benchmark > 0))
            line = line.replace([np.inf, -np.inf], np.nan)
            delta = line / line.shift(1).rolling(252).max() - 1
            if math.isfinite(delta.iloc[-1]):
                age = next((i for i, v in enumerate(delta.iloc[-1:-7:-1]) if v > 0), None)
                result[code] = {"distance": float(100 * delta.iloc[-1]), "age": age}
        except (KeyError, AttributeError, ValueError, TypeError):
            continue
    return result


def _facts(row, prefix):
    def number(field):
        value = row[prefix + field]
        if not value and field == "gain":
            return None
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("Nonfinite Daily metric")
        return result

    return {**{key: number(key) for key in ("gain", "length", "depth", "dry", "trigger")},
            **{key: date.fromisoformat(row[prefix + key]).isoformat()
               for key in ("start_date", "high_date", "peak_date")}}


def daily_view(records, kind, stamp, ref, base):
    item = next(((m, rows) for m, rows in records if m["snapshot_date"] == stamp), None)
    if not item:
        return None
    meta, rows = item
    if meta["kind"] != kind or meta["pool_ref"] != ref or meta["complete_ref"] != base:
        return None
    day = date.fromisoformat(stamp)
    previous, comparison = None, None
    for older, before in records:
        if older["kind"] != kind or older["snapshot_date"] >= stamp:
            continue
        weeks = monday_of_week(day) - monday_of_week(date.fromisoformat(older["snapshot_date"]))
        if ((kind == "complete" and weeks == timedelta(days=7)) or
                (kind == "midweek" and not weeks and older["complete_ref"] == base)):
            previous = sorted(c for c, r in before.items() if r["confirm_date"])
            comparison = older["snapshot_date"]
        break
    current = sorted(c for c, r in rows.items() if r["confirm_date"])
    pending = sorted(c for c, r in rows.items() if r["status"] == "PENDING")
    facts = {}
    for code in sorted(set(pending + current)):
        row = rows[code]
        data = {"rs": int(row["rs"]) if row["rs"] else None}
        if row["status"] == "PENDING":
            data["pending"] = _facts(row, "")
            data["pending"]["to_trigger"] = float(row["to_trigger"])
            if not math.isfinite(data["pending"]["to_trigger"]):
                raise ValueError("Invalid trigger distance")
        if row["confirm_date"]:
            data["confirm"] = dict(_facts(row, "confirmed_"), confirm_date=row["confirm_date"])
        facts[code] = data
    labels = {c: rows[c]["industry"] for c in facts}
    if previous:
        for code in previous:
            labels.setdefault(code, before[code]["industry"])
    return dict(available=True, date=stamp, comparison_date=comparison,
                members=dict(pending=pending, current=current, previous=previous),
                snapshot_industries=labels, facts=facts,
                missing=sum(r["status"] == "NO_DATA" for r in rows.values()))


def enrich(root, payload):
    payload["daily"] = {}
    for kind, path in POOLS.items():
        view = payload[kind]
        if not view["available"]:
            continue
        stamp = view["date"]
        try:
            ref = pool_ref(root, kind)
            version = pool_version(root, path)
            records = history(root, stamp, version)
            daily = daily_view(records, kind, stamp, ref, pool_ref(root, "complete"))
            if daily is not None:
                payload["daily"][kind] = daily
        except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
            LOG.warning("Daily %s unavailable: %s", kind, exc)
        try:
            codes = set(view["snapshot_industries"])
            codes.update(payload["daily"].get(kind, {}).get("facts", {}))
            if codes:
                view["lines"] = relative_highs(daily_tape(root, pool_ref(root, kind)), codes,
                                               date.fromisoformat(stamp))
        except Exception as exc:
            LOG.warning("RS Line %s unavailable: %s", kind, exc)
