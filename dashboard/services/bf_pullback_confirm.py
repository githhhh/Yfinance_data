"""Display only: consume strategy-owned BF Confirm facts, never infer events."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import subprocess

COMPLETE = "us/breakout_follow_pool.csv"
MIDWEEK = "us/breakout_follow_pool_midweek.csv"
EVENTS = "bf_pullback_events.json"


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


def _publication_ref(root, path):
    subprocess.check_output(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", path],
                            stderr=subprocess.PIPE, timeout=20)
    ref = subprocess.check_output(
        ["git", "-C", str(root), "log", "-1", "--first-parent", "--format=%H", "HEAD", "--", path],
        stderr=subprocess.PIPE, timeout=20).decode().strip()
    if not ref:
        raise ValueError("missing Pool publication")
    return ref


def _groups(observation):
    groups = {}
    seen = set()
    for event in observation["events"]:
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
            payload[kind] = _period(_groups(current), _groups(previous) if previous is not None else None,
                                    as_of=dates[kind], comparison=previous["date"] if previous is not None else None)
        except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as error:
            logging.warning("Pullback %s events unavailable: %s", kind, error)
    return payload
