"""Shared CSV contract. Each publication owns one date. Git owns older dates."""
from __future__ import annotations

import csv
import io
import logging
import re
import subprocess
from datetime import date, timedelta

import pandas as pd

from bf_snapshot import complete_snapshot_week, is_valid_complete_baseline
from pool_exit_watch_store import pool_identity, pool_version


DAILY = "us/bf_pullback_daily.csv"
POOLS = {"complete": "us/breakout_follow_pool.csv",
         "midweek": "us/breakout_follow_pool_midweek.csv"}
META = ("schema", "kind", "snapshot_date", "complete_ref", "pool_ref", "bf_version", "rs_ref")
DETAIL = ("peak_date", "high_date", "start_date", "gain", "length", "depth", "dry", "trigger")
LEGACY_FIELDS = (*META, "code", "industry", "rs", "admitted_date", "status", "anchor", "to_trigger",
                 *DETAIL, "confirm_date", *("confirmed_" + key for key in DETAIL))
FIELDS = (*LEGACY_FIELDS, "industry_rs")


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args],
                                   stderr=subprocess.PIPE, timeout=60)


def pool_ref(root, kind):
    return git(root, "log", "-1", "--first-parent", "--format=%H", "--", POOLS[kind]).decode().strip()


def _pool_source(root, kind):
    path = POOLS[kind]
    git(root, "diff", "--quiet", "HEAD", "--", path)
    ref = pool_ref(root, kind)
    if not ref:
        raise ValueError("Missing Pool publication")
    frame = pd.read_csv(root / path, dtype={"code": str}, keep_default_na=False,
                        usecols=["code", "snapshot_date"])
    stamp, _ = pool_identity(frame)
    return dict(kind=kind, snapshot_date=stamp, pool_ref=ref,
                bf_version=pool_version(root, path, ref=ref))


def published_pools(root):
    """Current clean Pool publications, independent of Weekly event archives."""
    complete = _pool_source(root, "complete")
    baseline = date.fromisoformat(complete["snapshot_date"])
    complete_snapshot_week(baseline)
    base = complete["pool_ref"]
    pools = {"complete": dict(complete, complete_ref=base)}
    if (root / POOLS["midweek"]).exists():
        try:
            midweek = _pool_source(root, "midweek")
            if is_valid_complete_baseline(baseline, date.fromisoformat(midweek["snapshot_date"])):
                if midweek["bf_version"] != complete["bf_version"]:
                    raise ValueError("Midweek and Complete BF versions differ")
                pools["midweek"] = dict(midweek, complete_ref=base)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            logging.warning("Midweek Pool unavailable: %s", exc)
    return pools


def daily_tape(root, ref):
    """A later PKL must never change an older review."""
    paths = git(root, "ls-tree", "-r", "--name-only", ref, "results_pkl").decode().splitlines()
    path, = [p for p in paths if re.fullmatch(r"results_pkl/stock_data_\d{6}_1d\.pkl", p)]
    raw = pd.read_pickle(io.BytesIO(git(root, "show", f"{ref}:{path}")))
    tape = {}
    for code, frame in raw.items():
        try:
            tape[code] = pd.DataFrame(**frame) if isinstance(frame, dict) else frame
        except (TypeError, ValueError):
            tape[code] = None
    return tape


def encode(meta, rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    # One metadata-only row preserves an authoritative empty publication.
    for row in rows or [{}]:
        writer.writerow({**row, **meta})
    return out.getvalue()


def decode(text):
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames not in (list(LEGACY_FIELDS), list(FIELDS)):
        raise ValueError("Daily schema mismatch")
    rows = list(reader)
    if not rows:
        raise ValueError("Missing Daily metadata")
    meta = {k: rows[0][k] for k in META}
    if meta["schema"] != "1" or meta["kind"] not in POOLS or not meta["bf_version"]:
        raise ValueError("Invalid Daily version")
    for field in ("rs_ref", "pool_ref", "complete_ref"):
        if not re.fullmatch("[0-9a-f]{40}", meta[field]):
            raise ValueError("Invalid Daily source")
    day = date.fromisoformat(meta["snapshot_date"])
    by_code = {}
    for r in rows:
        r.setdefault("industry_rs", "")
        code = r["code"]
        if None in r or None in r.values() or any(r[k] != meta[k] for k in META):
            raise ValueError("Mixed Daily snapshot")
        if not code and len(rows) == 1 and not any(r[k] for k in FIELDS[len(META):]):
            break
        if not code or code in by_code or r["status"] not in {"IDLE", "PENDING", "NO_DATA"}:
            raise ValueError("Invalid Daily member")
        settled = meta["kind"] == "complete" and (r["confirm_date"] or r["status"] == "PENDING")
        if not r["admitted_date"] and not settled:
            raise ValueError("Missing Daily admission")
        if r["anchor"] and date.fromisoformat(r["anchor"]) > day:
            raise ValueError("Future Daily peak")
        if ((r["admitted_date"] and date.fromisoformat(r["admitted_date"]) > day)
                or any(r[k] and not 0 <= int(r[k]) <= 99 for k in ("rs", "industry_rs"))):
            raise ValueError("Invalid Daily admission")
        if r["confirm_date"]:
            confirmed = date.fromisoformat(r["confirm_date"])
            if not day - timedelta(days=day.weekday()) <= confirmed <= day:
                raise ValueError("Wrong Daily confirmation week")
        by_code[code] = r
    return meta, by_code


def history(root, day, version):
    """Latest revision per market date, never compare against an incompatible generation."""
    if not (root / DAILY).exists():
        return []
    refs = git(root, "log", "-30", "--first-parent", "--format=%H", "--", DAILY).decode().splitlines()
    results = {}
    for ref in refs:
        meta, rows = decode(git(root, "show", f"{ref}:{DAILY}").decode())
        stamp = meta["snapshot_date"]
        if meta["bf_version"] != version:
            break
        if stamp <= day:
            results.setdefault(stamp, (meta, rows))
    return [results[key] for key in sorted(results, reverse=True)]
