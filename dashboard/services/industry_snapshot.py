"""Public Industry facts. Use the two published revisions, never the tip tape."""
from datetime import date
import logging
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from bf_pullback_daily_store import POOLS, daily_tape, git, history, published_pools
from bf_structure_watch_store import STRUCTURE_META_PATH, STRUCTURE_PATH, load_structure_watch
from dashboard.services.pullback_review import _close
from dashboard.services.rs_reference import _reference

LOG = logging.getLogger(__name__)


def returns(tape, codes, start, end):
    """Exact sessions on one adjustment basis. Never forward-fill a missing bar."""
    result = {}
    if start >= end:
        return result
    for code in codes:
        try:
            close = _close(tape[code], end)
            a, b = float(close.at[start]), float(close.at[end])
            if min(a, b) > 0 and math.isfinite(a) and math.isfinite(b):
                value = (b / a - 1) * 100
                if math.isfinite(value):
                    result[code] = value
        except (KeyError, AttributeError, TypeError, ValueError, OverflowError):
            continue
    return result


def _weekend_structure(root, source):
    # Reuse the existing date, hash and visibility checks on the archived files.
    with TemporaryDirectory() as folder:
        for path in (POOLS["complete"], STRUCTURE_PATH, STRUCTURE_META_PATH):
            target = Path(folder) / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(git(root, "show", f"{source['pool_ref']}:{path}"))
        view = load_structure_watch(folder)
    if (view["status"] not in ("AVAILABLE", "EMPTY")
            or view["meta"]["bf_version"] != source["bf_version"]):
        raise ValueError("No matching Complete structure")
    return view


def _members(snapshot, pullback, watch, kind, structure):
    stamp = snapshot["meta"][kind + "_snapshot_date"]
    key = "weekend" if kind == "complete" else kind
    codes = {r["code"] for r in snapshot["views"][key]["rows"]}
    weekly = pullback[kind]
    if weekly["available"] and weekly["date"] == stamp:
        for field in ("current", "pending"):
            codes.update(weekly["members"][field])
    if watch["dates"].get(kind) == stamp and not (kind == "midweek" and watch.get("midweek_fallback")):
        codes.update(r["code"] for r in watch[kind] if r["phase"] != "TREND_ENDED")
    if (structure.get("meta") or {}).get("snapshot_date") == stamp:
        codes.update(r["code"] for r in structure["rows"] if r["default_visible"])
    return codes


def _daily(root, source):
    for meta, rows in history(root, source["snapshot_date"], source["bf_version"]):
        if all(meta[k] == source[k] for k in ("snapshot_date", "kind", "complete_ref", "pool_ref")):
            return meta["rs_ref"], set(rows)
    return None, set()


def build_industry(root, snapshot, pullback, watch, reference):
    mid = snapshot["default_period"] == "MIDWEEK" and snapshot["meta"]["midweek_available"]
    kind = "midweek" if mid else "complete"
    sources = published_pools(root)
    if any(sources[k]["snapshot_date"] != snapshot["meta"][k + "_snapshot_date"]
           for k in {"complete", kind}):
        raise ValueError("Mismatched Industry dates")
    complete = sources["complete"]
    start, end = complete["snapshot_date"], sources[kind]["snapshot_date"]
    structure = watch["structure"]
    issues = []
    base_structure = structure
    if mid:
        try:
            base_structure = _weekend_structure(root, complete)
        except Exception as exc:
            LOG.warning("Complete structure unavailable: %s", exc)
            issues.append("Weekend Structure")
            base_structure = {}
    base = _members(snapshot, pullback, watch, "complete", base_structure)
    current = _members(snapshot, pullback, watch, kind, structure)
    rs_ref = None
    for k in (("complete", "midweek") if mid else ("complete",)):
        try:
            ref, members = _daily(root, sources[k])
        except Exception as exc:
            LOG.warning("Daily membership unavailable: %s", exc)
            ref, members = None, set()
        if k == "complete":
            rs_ref = ref
            base.update(members)
            if mid and not ref:
                issues.append("Weekend Daily")
        if k == kind:
            current.update(members)
    if mid and (not pullback["complete"]["available"] or pullback["complete"]["date"] != start):
        issues.append("Weekend Weekly")
    if mid and watch["dates"].get("complete") != start:
        issues.append("Weekend Exit")
    result = dict(start=start, end=end, base=sorted(base), current=sorted(current),
                  industries={}, wtd={}, issues=issues)
    try:
        frozen = reference
        if frozen.get("meta", {}).get("market_session") != start and rs_ref:
            frozen = _reference(rs_ref)
        if frozen.get("meta", {}).get("market_session") != start:
            raise ValueError("Missing weekend RS")
        labels = {c: name for name, _, codes in frozen.get("industries") or [] for c in codes}
        labels.update({r[0]: r[-1] for r in frozen["stocks"] if r[-1]})
        result["industries"] = {c: labels.get(c, "Unclassified") for c in sorted(base)}
    except Exception as exc:
        LOG.warning("Weekend classification unavailable: %s", exc)
        issues.append("Weekend RS")
    if mid:
        try:
            tape = daily_tape(root, sources[kind]["pool_ref"])
            result["wtd"] = returns(tape, base | current, date.fromisoformat(start), date.fromisoformat(end))
        except Exception as exc:
            LOG.warning("Industry price tape unavailable: %s", exc)
            issues.append("WTD")
    return result
