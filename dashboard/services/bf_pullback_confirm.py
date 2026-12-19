"""Display only: consume strategy-owned BF Confirm facts, never infer events."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import subprocess

COMPLETE = "us/breakout_follow_pool.csv"
MIDWEEK = "us/breakout_follow_pool_midweek.csv"
EVENTS = "bf_pullback_events.json"


def _period(current=None, previous=None, *, baseline=None, baseline_date=None,
            kind="midweek", as_of=None, comparison=None) -> dict:
    groups = []
    if current is not None:
        for sector, industry in sorted(current.keys() | (previous or {}).keys() | (baseline or {}).keys()):
            key = sector, industry
            now = current.get(key, set())
            before = previous.get(key, set()) if previous is not None else None
            prior_only = before - now if before is not None else set()
            def change(code):
                if before is None:
                    return ""
                if kind == "complete":
                    return "both_weeks" if code in before else "current_week"
                return "" if code in before else "added"
            groups.append({
                "sector": sector, "industry": industry, "count": len(now),
                "pending_count": len((baseline or {}).get(key, set())),
                "previous_count": len(before) if before is not None else None,
                "tickers": [{"code": c, "change": change(c)} for c in sorted(now)]
                    + [{"code": c, "change": "previous_week" if kind == "complete" else "removed"}
                       for c in sorted(prior_only)],
            })
    def members(grouped):
        return sorted({code for codes in (grouped or {}).values() for code in codes})

    # A single frozen classification per code for display fallback. Prefer the
    # current window's Pending baseline; prior-only members retain their own
    # snapshot classification. Never let a taxonomy change duplicate a code.
    frozen = {}
    for grouped in (previous, current, baseline):
        for key, codes in (grouped or {}).items():
            frozen.update((code, key) for code in codes)
    sectors = {}
    for sector, industry in frozen.values():
        sectors.setdefault(industry, set()).add(sector)
    snapshot_industries = {
        code: (industry if len(sectors[industry]) == 1 else f"{industry} ({sector or 'Unknown sector'})")
        for code, (sector, industry) in sorted(frozen.items())
    }
    return {"snapshot_industries": snapshot_industries, "members": {"pending": members(baseline), "current": members(current),
                        "previous": members(previous) if previous is not None else None},
            "available": current is not None, "date": as_of, "baseline_date": baseline_date,
            "comparison_date": comparison, "groups": groups}


def _publication_ref(root, path):
    subprocess.check_output(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", path],
                            stderr=subprocess.PIPE, timeout=20)
    ref = subprocess.check_output(
        ["git", "-C", str(root), "log", "-1", "--first-parent", "--format=%H", "HEAD", "--", path],
        stderr=subprocess.PIPE, timeout=20).decode().strip()
    if not ref:
        raise ValueError("missing Pool publication")
    return ref


def _groups(rows):
    groups = {}
    seen = set()
    for event in rows:
        code, sector, industry = (event[key] for key in ("code", "sector", "industry"))
        if not all(isinstance(value, str) for value in (code, sector, industry)) or not code or not industry or code in seen:
            raise ValueError("invalid or duplicate Pullback event")
        seen.add(code)
        groups.setdefault((sector, industry), set()).add(code)
    return groups


def build_pullback_confirm_payload(root: Path, complete_path, midweek_path, meta,
                                   default_period: str) -> dict:
    dates = {kind: meta.get(f"{kind}_snapshot_date") for kind in ("complete", "midweek")}
    payload = {"default_period": "midweek" if default_period == "MIDWEEK" else "complete",
               **{kind: _period(as_of=day) for kind, day in dates.items()}}
    if Path(complete_path).resolve() != (root / COMPLETE).resolve():
        return payload
    try:
        source = json.loads((root / EVENTS).read_text(encoding="utf-8"))
        if source["schema"] != 1:
            return payload
        complete_ref = _publication_ref(root, COMPLETE)
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as error:
        logging.warning("Pullback events unavailable: %s", error)
        return payload

    for kind in ("complete", "midweek"):
        try:
            record = source[kind]
            if record is None or record["complete_ref"] != complete_ref:
                continue
            if kind == "midweek":
                if (not meta.get("midweek_baseline_available")
                        or Path(midweek_path).resolve() != (root / MIDWEEK).resolve()
                        or record["midweek_ref"] != _publication_ref(root, MIDWEEK)):
                    continue
            current, previous = record["current"], record["previous"]
            if not dates[kind] or current["date"] != dates[kind]:
                continue
            baseline = source["pending"] if kind == "midweek" else record["baseline"]
            baseline_date = baseline["date"]
            if not baseline_date or (kind == "midweek" and
                    (baseline["complete_ref"] != complete_ref or baseline_date != dates["complete"])):
                continue
            if kind == "complete" and previous is not None and previous["date"] != baseline_date:
                continue
            pending_groups = _groups(baseline["rows"])
            now = _groups(current["events"])
            before = _groups(previous["events"]) if previous is not None else None
            # Current events must belong to their own frozen cohort; the previous
            # Complete window uses a different cohort and is not constrained by it.
            for groups in (now, before if kind == "midweek" else None):
                if groups is not None and any(not codes <= pending_groups.get(key, set())
                                              for key, codes in groups.items()):
                    raise ValueError("Pullback event outside its frozen baseline")
            payload[kind] = _period(now, before, baseline=pending_groups, baseline_date=baseline_date,
                                    kind=kind, as_of=dates[kind],
                                    comparison=previous["date"] if previous is not None else None)
        except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as error:
            logging.warning("Pullback %s events unavailable: %s", kind, error)
    return payload
