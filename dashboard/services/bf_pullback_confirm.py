"""Read-only projection of published BF ordinary pullbacks, not a signal source.

Reuse the canonical published origin and peak; never rediscover an episode or
borrow MA10/Ceiling touch zones. As in those lifecycles, test Close against the
prior High before updating it. One ordinary episode is armed at most once.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from io import BytesIO
import logging
from math import isclose, isfinite
from pathlib import Path
import pickle
import subprocess

import pandas as pd

from bf_snapshot import is_valid_complete_baseline, monday_of_week
from dashboard.services.bf_observation import load_previous_midweek
from pool_exit_watch_store import (
    archive_pkl_paths,
    archived_complete_pool_ref,
    pool_identity,
    pool_version,
    published_complete_pools,
)

COMPLETE = "us/breakout_follow_pool.csv"
MIDWEEK = "us/breakout_follow_pool_midweek.csv"
MIN_PULLBACK_WEEKS = 3


@dataclass(frozen=True)
class Pending:
    origin: date
    peak: date
    trigger: float


def _week(value) -> date:
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError("missing Pullback market week")
    return monday_of_week(stamp.date())


def _price(value) -> float:
    result = float(value)
    if not isfinite(result) or result <= 0:
        raise ValueError("invalid Pullback price")
    return result


def _same_price(left, right) -> bool:
    return isclose(_price(left), _price(right), rel_tol=.0003, abs_tol=.005)


def _episode(row) -> tuple[date, date]:
    origin, peak = _week(row["breakout_date"]), _week(row["pullback_peak_date"])
    if origin > peak:
        raise ValueError("Pullback origin follows peak")
    return origin, peak


def _label(row) -> tuple[str, str]:
    sector, industry = (str(row.get(k) or "").strip() for k in ("sector", "industry"))
    if not sector or not industry or {sector.lower(), industry.lower()} & {"nan", "unknown", "n/a"}:
        return ("", "Unclassified")
    return sector, industry


def pending_high(peak_close: float, bars: list[tuple[float, float]]) -> float | None:
    """Completed post-peak (Close, High) bars of a *published* BF episode."""
    trigger = None
    for elapsed, (close, high) in enumerate(bars):
        if trigger is not None and elapsed >= MIN_PULLBACK_WEEKS and close > trigger:
            return None  # This episode has already confirmed.
        if close >= peak_close:
            return None  # Recovery ended the episode, even without a Confirm.
        trigger = high if trigger is None else max(high, trigger)
    return trigger if len(bars) >= MIN_PULLBACK_WEEKS else None


def pending_from_complete(rows, archive, snapshot_date: str) -> dict[str, Pending]:
    """Obtain a frozen trigger from the exact Complete vintage, never today's PKL."""
    if not isinstance(archive, dict):
        raise ValueError("invalid weekly archive")
    end_week = _week(snapshot_date)
    result = {}
    for row in rows:
        if not row.get("pullback_peak_date"):
            if float(row.get("pullback_count") or 0) > 0:
                raise ValueError("BF pullback is missing its published peak")
            continue
        origin, peak = _episode(row)
        if end_week < peak:
            raise ValueError("BF pullback peak follows snapshot")
        if end_week - peak < timedelta(weeks=MIN_PULLBACK_WEEKS):
            continue
        code = row["code"]
        source = archive[code]
        frame = pd.DataFrame(**source) if isinstance(source, dict) else source
        if not isinstance(frame, pd.DataFrame):
            raise ValueError(f"{code}: invalid weekly archive")
        frame = frame.loc[:, ["Close", "High"]].copy()
        frame.index = [_week(stamp) for stamp in frame.index]
        frame = frame.loc[(frame.index >= peak) & (frame.index <= end_week)]
        expected = [x.date() for x in pd.date_range(peak, end_week, freq="W-MON")]
        if list(frame.index) != expected:
            raise ValueError(f"{code}: incomplete or unordered anchor archive")
        if not _same_price(frame.iloc[-1]["Close"], row["latest_close"]):
            raise ValueError(f"{code}: archive and published Close differ")
        if not _same_price(frame.iloc[0]["High"], row["pullback_peak_price"]):
            raise ValueError(f"{code}: archive and published peak High differ")
        bars = [(_price(c), _price(h)) for c, h in frame.iloc[1:].itertuples(index=False, name=None)]
        trigger = pending_high(_price(frame.iloc[0]["Close"]), bars)
        if trigger is not None:
            result[code] = Pending(origin, peak, trigger)
    return result


def project_confirms(frozen: dict[str, Pending], baseline_rows, target_rows) -> dict:
    """Only match a known, same-episode member of the same source industry."""
    baseline = {row["code"]: row for row in baseline_rows}
    result = {}
    for row in target_rows:
        code = row["code"]
        pending = frozen.get(code)
        if pending is None or not row.get("pullback_peak_date"):
            continue
        label = _label(row)
        if label != _label(baseline[code]) or _episode(row) != (pending.origin, pending.peak):
            continue
        # A split or other price rebase must not cross an old nominal trigger.
        if not _same_price(row["pullback_peak_price"], baseline[code]["pullback_peak_price"]):
            continue
        if _price(row["latest_close"]) > pending.trigger:
            result.setdefault(label, set()).add(code)
    return result


def _period(current=None, previous=None, *, as_of=None, comparison=None) -> dict:
    groups = []
    if current is not None:
        for sector, industry in sorted(current.keys() | (previous or {}).keys()):
            key = sector, industry
            now = current.get(key, set())
            before = previous.get(key, set()) if previous is not None else None
            removed = before - now if before is not None else set()
            groups.append({
                "sector": sector, "industry": industry, "count": len(now),
                "previous_count": len(before) if before is not None else None,
                "tickers": [
                    {"code": c, "change": "added" if before is not None and c not in before else ""}
                    for c in sorted(now)
                ] + [{"code": c, "change": "removed"} for c in sorted(removed)],
            })
    return {"available": current is not None, "date": as_of,
            "comparison_date": comparison, "groups": groups}


def _git(root: Path, *args) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args],
                                   stderr=subprocess.PIPE, timeout=20)


def _next_week(old, new) -> bool:
    return _week(new["snapshot_date"]) - _week(old["snapshot_date"]) == timedelta(weeks=1)


_DATA_ERRORS = (OSError, RuntimeError, ValueError, TypeError, KeyError, EOFError,
                pickle.UnpicklingError, subprocess.SubprocessError)


def build_pullback_confirm_payload(root: Path, complete_path, midweek_path, meta,
                                   default_period: str) -> dict:
    """Optional file: a data failure disables only this independent projection."""
    complete_date = meta.get("complete_snapshot_date")
    midweek_date = meta.get("midweek_snapshot_date")
    payload = {
        "default_period": "midweek" if default_period == "MIDWEEK" else "complete",
        "complete": _period(as_of=complete_date),
        "midweek": _period(as_of=midweek_date),
    }
    if Path(complete_path).resolve() != (root / COMPLETE).resolve() or not complete_date:
        return payload

    frozen_cache = {}

    def frozen(record):
        ref = record["ref"]
        if ref not in frozen_cache:
            vintage = archived_complete_pool_ref(root, ref, record["snapshot_date"])
            if pool_version(root, COMPLETE, ref=vintage) != version(record):
                raise ValueError("BF version differs from archived Complete publication")
            _, path = archive_pkl_paths(root, vintage)
            # Read only the project-owned archive at the selected Git publication.
            tape = pd.read_pickle(BytesIO(_git(root, "show", f"{vintage}:{path}")))
            frozen_cache[ref] = pending_from_complete(record["rows"], tape, record["snapshot_date"])
        return frozen_cache[ref]

    def version(record):
        return pool_version(root, COMPLETE, ref=record["ref"])

    try:
        _git(root, "diff", "--quiet", "HEAD", "--", COMPLETE)
        records = published_complete_pools(root, limit=3, ref="HEAD")
        if not records or records[0]["snapshot_date"] != complete_date:
            raise ValueError("Complete Pullback date does not match published input")
        complete = records[0]
        complete_version = version(complete)
    except _DATA_ERRORS as error:
        logging.warning("Pullback Complete source unavailable: %s", error)
        return payload

    try:
        if len(records) >= 2:
            prior = records[1]
            if _next_week(prior, complete) and version(prior) == complete_version:
                now = project_confirms(frozen(prior), prior["rows"], complete["rows"])
                payload["complete"] = _period(now, as_of=complete_date)
                if len(records) == 3 and _next_week(records[2], prior) and version(records[2]) == complete_version:
                    previous = project_confirms(frozen(records[2]), records[2]["rows"], prior["rows"])
                    payload["complete"] = _period(now, previous, as_of=complete_date,
                                                  comparison=prior["snapshot_date"])
    except _DATA_ERRORS as error:
        logging.warning("Pullback Complete comparison unavailable: %s", error)

    if (Path(midweek_path).resolve() != (root / MIDWEEK).resolve() or not midweek_date
            or not meta.get("midweek_baseline_available")
            or not is_valid_complete_baseline(date.fromisoformat(complete_date),
                                              date.fromisoformat(midweek_date))):
        return payload
    try:
        _git(root, "diff", "--quiet", "HEAD", "--", MIDWEEK)
        if pool_version(root, MIDWEEK) != complete_version:
            raise ValueError("Midweek Pullback comparison uses different BF versions")
        frame = pd.read_csv(midweek_path, dtype={"code": str}, keep_default_na=False,
                            float_precision="round_trip")
        if pool_identity(frame)[0] != midweek_date:
            raise ValueError("Midweek Pullback date does not match published input")
        pending = frozen(complete)
        current = project_confirms(pending, complete["rows"], frame.to_dict("records"))
        payload["midweek"] = _period(current, as_of=midweek_date)
        previous, verified = load_previous_midweek(root, date.fromisoformat(midweek_date),
                                                   with_history_status=True)
        if verified:
            previous_rows = (previous.astype(object).where(previous.notna(), None).to_dict("records")
                             if previous is not None else [])
            previous_date = pool_identity(previous)[0] if previous is not None else complete_date
            earlier = project_confirms(pending, complete["rows"], previous_rows)
            payload["midweek"] = _period(current, earlier, as_of=midweek_date,
                                         comparison=previous_date)
    except _DATA_ERRORS as error:
        logging.warning("Pullback Midweek comparison unavailable: %s", error)
    return payload
