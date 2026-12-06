"""Latest-only BF Structure Watch CSV contract. No trading or download rules."""
from __future__ import annotations

import csv
import io
import logging
import math
import os
import re
import tempfile
from datetime import date
from hashlib import sha256
from pathlib import Path

import pandas as pd

from bf_snapshot import monday_of_week, is_valid_complete_baseline
from pool_exit_watch_store import pool_identity, bf_version_tuple

STRUCTURE_PATH = "us/bf_structure_watch.csv"
STRUCTURE_META_PATH = "us/bf_structure_watch_meta.csv"
STRUCTURE_COLUMNS = (
    "code", "ceiling", "ceiling_date", "latest_close", "vs_ceiling_pct",
    "breakout_date", "state", "last_loss_date", "last_reclaim_date",
    "trend_end_date", "pullback_touch_date", "pullback_confirm_date",
    "pending_high", "unavailable_reason", "gap_weeks",
)
META_COLUMNS = (
    "snapshot_date", "snapshot_kind", "bf_version", "pool_sha256", "csv_sha256",
    "status", "pre_breakout_alert_min_pct", "scanned_count", "excluded_count",
    "failed_count", "failure_details",
)
STATES = frozenset({
    "AWAITING_BREAKOUT", "AWAITING_POOL_ENTRY", "CEILING_LOST",
    "TREND_ENDED", "STRUCTURE_UNAVAILABLE",
})
POOL_PATHS = {
    "complete": "us/breakout_follow_pool.csv",
    "midweek": "us/breakout_follow_pool_midweek.csv",
}
_DATE_FIELDS = (
    "ceiling_date", "breakout_date", "last_loss_date", "last_reclaim_date",
    "trend_end_date", "pullback_touch_date", "pullback_confirm_date",
)


def _csv_bytes(columns, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def _read_csv(raw, columns):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    if reader.fieldnames != list(columns):
        raise ValueError("Structure Watch schema mismatch")
    rows = list(reader)
    if any(None in row or any(v is None for v in row.values()) for row in rows):
        raise ValueError("Malformed Structure Watch row")
    return rows


def _date(value):
    if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
        raise ValueError("Noncanonical Structure Watch date")
    return date.fromisoformat(value)


def _finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Nonfinite Structure Watch number")
    return number


def _count(value):
    if not re.fullmatch(r"0|[1-9][0-9]*", str(value)):
        raise ValueError("Invalid Structure Watch count")
    return int(value)


def _threshold(value):
    result = _finite(value)
    if not -100 < result < 0:
        raise ValueError("Invalid Structure Watch display threshold")
    return result


def _sha(value):
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Invalid Structure Watch digest")
    return value


def _parse_rows(raw, snapshot_date):
    cutoff = _date(snapshot_date)
    seen = set()
    rows = _read_csv(raw, STRUCTURE_COLUMNS)
    for row in rows:
        code = row["code"]
        if not code or code != code.strip() or code == "nan" or code in seen:
            raise ValueError("Invalid/duplicate Structure Watch code")
        seen.add(code)
        if row["state"] not in STATES:
            raise ValueError("Unknown Structure Watch state")
        for key in ("ceiling", "latest_close", "vs_ceiling_pct"):
            row[key] = _finite(row[key])
        if min(row["ceiling"], row["latest_close"]) <= 0:
            raise ValueError("Nonpositive Structure Watch price")
        if not math.isclose(row["vs_ceiling_pct"],
                            (row["latest_close"] / row["ceiling"] - 1) * 100,
                            abs_tol=1e-10, rel_tol=1e-12):
            raise ValueError("Structure Watch distance differs from prices")
        for key in _DATE_FIELDS:
            if row[key] and _date(row[key]) > cutoff:
                raise ValueError("Future Structure Watch event")
            row[key] = row[key] or None
        if row["state"] != "STRUCTURE_UNAVAILABLE" and not row["ceiling_date"]:
            raise ValueError("Structure Watch requires a known anchor")
        if any(row[k] and row["ceiling_date"] and row[k] < row["ceiling_date"]
               for k in _DATE_FIELDS[1:]):
            raise ValueError("Structure Watch event precedes its anchor")
        if bool(row["unavailable_reason"]) != (row["state"] == "STRUCTURE_UNAVAILABLE"):
            raise ValueError("Structure Watch availability reason mismatch")
        row["unavailable_reason"] = row["unavailable_reason"] or None
        row["gap_weeks"] = _count(row["gap_weeks"]) if row["gap_weeks"] else None
        row["pending_high"] = _finite(row["pending_high"]) if row["pending_high"] else None
        if row["pending_high"] is not None and row["pending_high"] <= 0:
            raise ValueError("Invalid pending high")
    return rows


def _parse_meta(raw):
    meta, = _read_csv(raw, META_COLUMNS)
    _date(meta["snapshot_date"])
    if meta["snapshot_kind"] not in POOL_PATHS:
        raise ValueError("Invalid Structure Watch kind")
    bf_version_tuple(meta["bf_version"])
    _sha(meta["pool_sha256"])
    _sha(meta["csv_sha256"])
    if meta["status"] not in ("COMPLETE", "UNAVAILABLE"):
        raise ValueError("Invalid Structure Watch publication status")
    meta["pre_breakout_alert_min_pct"] = (
        _threshold(meta["pre_breakout_alert_min_pct"])
        if meta["pre_breakout_alert_min_pct"] else None)
    for key in ("scanned_count", "excluded_count", "failed_count"):
        meta[key] = _count(meta[key])
    if meta["status"] == "COMPLETE" and (
            meta["failed_count"] or meta["failure_details"] or
            meta["pre_breakout_alert_min_pct"] is None):
        raise ValueError("Complete Structure Watch contains failures")
    if meta["status"] == "UNAVAILABLE" and not meta["failure_details"]:
        raise ValueError("Unavailable Structure Watch requires a reason")
    return meta


def _read_pool(raw):
    return pd.read_csv(io.BytesIO(raw), dtype={"code": str},
                       keep_default_na=False, na_values=[""], float_precision="round_trip",
                       encoding="utf-8-sig")


def _pool_date(path):
    try:
        frame = pd.read_csv(path, usecols=["snapshot_date"], dtype=str,
                            keep_default_na=False, encoding="utf-8-sig")
    except FileNotFoundError:
        return None
    values = set(frame["snapshot_date"])
    if not values:
        return None
    if len(values) != 1:
        raise ValueError("Pool dates are not unique")
    return _date(next(iter(values)))


def latest_pool_identity(root):
    """Latest date wins; Complete wins an equal-date tie."""
    options = []
    for kind, relative in POOL_PATHS.items():
        value = _pool_date(Path(root) / relative)
        if value is not None:
            options.append((value, kind == "complete", kind))
    if not options:
        return None
    value, _, kind = max(options)
    return value.isoformat(), kind


def previous_structure_date(root):
    """Only a valid prior metadata record can guard against date rollback."""
    try:
        return _parse_meta((Path(root) / STRUCTURE_META_PATH).read_bytes())["snapshot_date"]
    except (OSError, ValueError, TypeError, KeyError, csv.Error):
        return None


def build_artifacts(payload, pool_bytes, *, kind, bf_version):
    """Deterministic bytes, validated against the final authority Pool."""
    pool = _read_pool(pool_bytes)
    source, _ = pool_identity(pool)
    codes = set(pool["code"])
    base = dict(snapshot_date=source, snapshot_kind=kind, bf_version=bf_version,
                pool_sha256=sha256(pool_bytes).hexdigest())

    def finish(rows, status, threshold, scanned, excluded, failures, details):
        raw = _csv_bytes(STRUCTURE_COLUMNS, rows)
        meta = dict(base, csv_sha256=sha256(raw).hexdigest(), status=status,
                    pre_breakout_alert_min_pct=threshold, scanned_count=scanned,
                    excluded_count=excluded, failed_count=failures,
                    failure_details=details)
        metadata = _csv_bytes(META_COLUMNS, [meta])
        _parse_meta(metadata)
        parsed = _parse_rows(raw, source)
        if codes.intersection(row["code"] for row in parsed):
            raise ValueError("Structure Watch overlaps its current BF Pool")
        return raw, metadata

    try:
        rejected = _count(payload["rejected_count"])
        excluded = _count(payload["excluded_count"])
        failures = payload["failures"]
        if not isinstance(failures, dict) or any(
                not isinstance(k, str) or not isinstance(v, str) for k, v in failures.items()):
            raise ValueError("Invalid Structure Watch failure facts")
        threshold = payload["pre_breakout_alert_min_pct"]
        threshold = None if threshold is None else _threshold(threshold)
        rows = payload["rows"]
        if not isinstance(rows, list) or any(
                not isinstance(row, dict) or set(row) != set(STRUCTURE_COLUMNS)
                or not isinstance(row["code"], str) for row in rows):
            raise ValueError("Invalid Structure Watch facts")
        if failures:
            if excluded > rejected:
                raise ValueError("Invalid coverage")
            details = ";".join(f"{k}:{v}" for k, v in sorted(failures.items()))
            return finish([], "UNAVAILABLE", threshold, len(codes) + rejected,
                          excluded, len(failures), details)
        if excluded + len(rows) != rejected:
            raise ValueError("Incomplete Structure Watch coverage")
        return finish(sorted(rows, key=lambda row: row["code"]), "COMPLETE", threshold,
                      len(codes) + rejected, excluded, 0, "")
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, csv.Error) as exc:
        logging.warning("Structure Watch publication unavailable: %s", type(exc).__name__)
        return finish([], "UNAVAILABLE", None, len(codes), 0, 1,
                      "PUBLICATION:" + type(exc).__name__)


def replace_artifacts(root, raw, metadata):
    """Stage both complete files before replacement under the managed Git lock.

    A failure replacing either file aborts the shared publication; consumers
    verify the CSV digest, so a half replacement cannot look complete.
    """
    staged = []
    try:
        for relative, content in ((STRUCTURE_PATH, raw), (STRUCTURE_META_PATH, metadata)):
            target = Path(root) / relative
            fd, name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".pending",
                                        dir=target.parent)
            staged.append((Path(name), target))
            with os.fdopen(fd, "wb") as handle:
                handle.write(content)
        for pending, target in staged:
            os.replace(pending, target)
        if ((Path(root) / STRUCTURE_PATH).read_bytes() != raw or
                (Path(root) / STRUCTURE_META_PATH).read_bytes() != metadata):
            raise RuntimeError("Structure Watch replacement verification failed")
    finally:
        for pending, _ in staged:
            pending.unlink(missing_ok=True)


def load_structure_watch(root, watch_payload=None):
    """Read-only dashboard projection. An empty snapshot is not missing."""
    root = Path(root)
    def unavailable(status, meta=None):
        return {"status": status, "meta": meta, "rows": []}

    meta_path, data_path = root / STRUCTURE_META_PATH, root / STRUCTURE_PATH
    if not meta_path.exists() and not data_path.exists():
        return unavailable("MISSING")
    if not meta_path.is_file() or not data_path.is_file():
        return unavailable("INVALID")
    meta = None
    try:
        meta = _parse_meta(meta_path.read_bytes())
        raw = data_path.read_bytes()
        if sha256(raw).hexdigest() != meta["csv_sha256"]:
            return unavailable("INVALID", meta)
        identity = (meta["snapshot_date"], meta["snapshot_kind"])
        if latest_pool_identity(root) != identity:
            return unavailable("STALE", meta)
        pool_raw = (root / POOL_PATHS[meta["snapshot_kind"]]).read_bytes()
        if sha256(pool_raw).hexdigest() != meta["pool_sha256"]:
            return unavailable("STALE", meta)
        pool = _read_pool(pool_raw)
        source, _ = pool_identity(pool)
        if source != meta["snapshot_date"]:
            return unavailable("INVALID", meta)
        if (root / ".git").exists():
            from pool_exit_watch_store import pool_version
            if meta["bf_version"] != pool_version(root, POOL_PATHS[meta["snapshot_kind"]]):
                raise RuntimeError("Structure Watch version differs from corresponding Pool")
        rows = _parse_rows(raw, source)
        if meta["status"] == "UNAVAILABLE":
            return unavailable("UNAVAILABLE" if not rows else "INVALID", meta)
        if (set(pool["code"]).intersection(row["code"] for row in rows) or
                meta["scanned_count"] != len(pool) + meta["excluded_count"] + len(rows)):
            return unavailable("INVALID", meta)
        # Cross-link only the same dated, usable Exit Watch projection; do not
        # use its Complete fallback as if it were the current Midweek view.
        kind = meta["snapshot_kind"]
        watch = watch_payload or {}
        dates = watch.get("dates", {})
        linked = None
        if (watch.get("available") and dates.get(kind) == source and
                kind not in watch.get("errors", {})):
            if kind == "complete" or (
                    dates.get("complete") and
                    is_valid_complete_baseline(_date(dates["complete"]), _date(source))):
                linked = {r["code"]: r for r in watch.get(kind, [])
                          if r["phase"] in ("AWAITING_DATA", "OBSERVING", "PROVISIONAL_OUT")}
        week = monday_of_week(_date(source))
        for row in rows:
            row["current_events"] = [
                label for field, label in (("breakout_date", "Breakout"),
                    ("last_loss_date", "Lost"), ("last_reclaim_date", "Reclaim"),
                    ("pullback_confirm_date", "Pullback"))
                if row[field] and monday_of_week(_date(row[field])) == week
            ] if row["state"] != "STRUCTURE_UNAVAILABLE" else []
            row["default_visible"] = (
                row["state"] in ("AWAITING_POOL_ENTRY", "CEILING_LOST") or
                (row["state"] == "AWAITING_BREAKOUT" and
                 meta["pre_breakout_alert_min_pct"] <= row["vs_ceiling_pct"] <= 0))
            other = linked.get(row["code"]) if linked is not None else None
            row["exit_link_available"] = linked is not None
            row["exit_phase"] = other["phase"] if other else None
            row["exit_original_ceiling"] = other["original_ceiling"] if other else None
        return {"status": "AVAILABLE" if rows else "EMPTY", "meta": meta, "rows": rows}
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, csv.Error):
        return unavailable("INVALID", meta)
