"""Final Pages gate: validate only snapshots actually exposed by the build."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pool_exit_watch_store import (
    pool_version, published_watch_record, validate_published_cutover,
)
from dashboard.services.bf_observation import load_previous_midweek
from datetime import date


def validate_release(root: Path, site: Path) -> None:
    dashboard = json.loads((site / "data/dashboard.json").read_text())
    watch = json.loads((site / "data/pool_exit_watch.json").read_text())
    meta = dashboard["meta"]
    complete = pool_version(root, "us/breakout_follow_pool.csv")
    pair = published_watch_record(root, ref="HEAD")
    validate_published_cutover(root)
    if (not watch["available"] or pair["bf_version"] != complete
            or watch["dates"].get("complete") != meta["complete_snapshot_date"]
            or pair["source"] != meta["complete_snapshot_date"]
            or {r["code"] for r in watch["complete"]} != {r["code"] for r in pair["rows"]}):
        raise ValueError("Pages Complete Pool/Watch version or identity mismatch")
    if meta["midweek_available"]:
        midweek = pool_version(root, "us/breakout_follow_pool_midweek.csv")
        if complete != midweek:
            raise ValueError("Pages Midweek Pool uses a different BF generation")
        if meta["review_comparison_basis"] == "MIDWEEK":
            previous, verified = load_previous_midweek(root, date.fromisoformat(meta["midweek_snapshot_date"]),
                                                     with_history_status=True)
            if not verified or previous is None or str(previous["snapshot_date"].iloc[0]) != meta["review_comparison_date"]:
                raise ValueError("Pages Review comparison baseline is not verified")
    # Watch has its own selectable Period; Pool availability cannot exempt it.
    if not watch["midweek_fallback"]:
        midweek_pair = published_watch_record(root, ref="HEAD", midweek=True)
        if (midweek_pair["bf_version"] != complete
                or watch["dates"].get("midweek") != midweek_pair["source"]
                or (meta["midweek_available"] and midweek_pair["source"] != meta["midweek_snapshot_date"])
                or {r["code"] for r in watch["midweek"]} != {r["code"] for r in midweek_pair["rows"]}):
            raise ValueError("Pages Midweek Watch/Pool version or identity mismatch")
    structure = watch["structure"]
    if structure["meta"] is not None and structure["status"] != "STALE":
        item = structure["meta"]
        version = pool_version(root, "us/breakout_follow_pool.csv" if item["snapshot_kind"] == "complete"
                               else "us/breakout_follow_pool_midweek.csv")
        if (item["bf_version"] != version or
                (structure["status"] in ("AVAILABLE", "EMPTY") and version != complete)):
            raise ValueError("Pages Structure/Pool BF version mismatch")


if __name__ == "__main__":
    validate_release(ROOT, Path(sys.argv[1]))
    print("BF production snapshot comparison contract: PASS")
