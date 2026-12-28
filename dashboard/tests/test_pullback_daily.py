import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from bf_pullback_daily_store import decode, encode
from dashboard.services.pullback_review import daily_view, relative_highs


class DailyReview(unittest.TestCase):
    def setUp(self):
        self.meta = dict(schema="1", kind="midweek", snapshot_date="2026-12-10",
                         complete_ref="a"*40, pool_ref="b"*40, rs_ref="c"*40, bf_version="0.0.3")
        self.row = dict(code="X", industry="Software", admitted_date="2026-12-04", rs=84,
                        status="PENDING", peak_date="2026-12-09", start_date="2026-12-07",
                        high_date="2026-12-08", length=1, dry=2, gain=14, depth=-4,
                        trigger=123, to_trigger=-2)

    def test_empty_differs_from_missing_or_stale(self):
        record = decode(encode(self.meta, []))
        args = ("midweek", "2026-12-10", "b"*40, "a"*40)
        self.assertTrue(daily_view([record], *args)["available"])
        self.assertIsNone(daily_view([], *args))
        self.assertIsNone(daily_view([record], *args[:-1], "c"*40))
        with self.assertRaises(ValueError):
            decode(encode(self.meta, [self.row, self.row]))

    def test_snapshot_only_fields_and_pending(self):
        record = decode(encode(self.meta, [self.row]))
        view = daily_view([record], "midweek", "2026-12-10", "b"*40, "a"*40)
        self.assertEqual(view["members"], dict(pending=["X"], current=[], previous=None))
        self.assertEqual(view["facts"]["X"]["pending"]["to_trigger"], -2)
        self.assertEqual(view["facts"]["X"]["rs"], 84)
        self.assertNotIn("rs_ref", str(view))

    def test_no_shortened_window_future_prices_or_false_equal_high(self):
        dates = pd.bdate_range("2025-01-02", periods=260)
        tape = {k: pd.DataFrame({"Close": [100.0]*260}, index=dates) for k in ("X", "^GSPC")}
        tape["X"].iloc[253:, 0] = [105,105,104,103,102,101,300]
        line = lambda i: relative_highs(tape, ["X"], dates[i].date()).get("X")
        self.assertIsNone(line(251))
        self.assertEqual(line(252), {"age": None, "distance": 0})
        self.assertEqual(line(253)["age"], 0)
        self.assertEqual(line(254)["age"], 1)
        self.assertEqual(line(258)["age"], 5)
        tape["X"] = tape["X"].drop(dates[240])
        self.assertIsNone(line(258))

    def test_settled_pending_and_legacy_header(self):
        meta = dict(self.meta, kind="complete", pool_ref="a"*40, snapshot_date="2026-12-11")
        row = dict(self.row, admitted_date="")
        self.assertFalse(decode(encode(meta, [row]))[1]["X"]["admitted_date"])
        with self.assertRaises(ValueError):
            decode(encode(self.meta, [row]))
        with self.assertRaises(ValueError):
            decode(encode(meta, [dict(row, status="IDLE")]))
        legacy = encode(self.meta, [self.row])
        if "industry_rs" in legacy:
            legacy = "\n".join(line.rsplit(",", 1)[0] for line in legacy.splitlines())
        self.assertEqual(decode(legacy)[1]["X"]["industry_rs"], "")
        with self.assertRaises(ValueError):
            decode(encode(self.meta, [dict(self.row, industry_rs=100)]))

    def test_no_prior_members_and_frozen_ranks(self):
        before = dict(self.meta, snapshot_date="2026-12-09")
        older = decode(encode(before, [dict(self.row, code="OLD", confirm_date="2026-12-09")]))
        item = decode(encode(self.meta, [dict(self.row, industry_rs=91)]))
        view = daily_view([item, older], "midweek", "2026-12-10", "b"*40, "a"*40)
        self.assertEqual(view["members"], dict(pending=["X"], current=[], previous=None))
        self.assertEqual(view["snapshot_industries"], {"X": "Software"})
        self.assertEqual(view["industry_rs"], {"Software": 91})

    def test_no_weekly_events_still_loads_daily_and_shared_lines(self):
        from dashboard.services import pullback_review as review
        item = decode(encode(self.meta, [self.row]))
        payload = {"complete": {"available": False, "date": None},
                   "midweek": {"available": False, "date": "2026-12-10", "snapshot_industries": {}}}
        lines = {"X": {"distance": 1, "age": 0}}
        with patch.object(review, "published_pools", return_value={"midweek": self.meta}), \
                patch.object(review, "history", return_value=[item]), \
                patch.object(review, "daily_tape", return_value={}), \
                patch.object(review, "relative_highs", return_value=lines):
            review.enrich(Path("."), payload)
        self.assertEqual(payload["daily"]["midweek"]["members"]["pending"], ["X"])
        self.assertEqual(payload["lines"]["midweek"], lines)


def test_daily_pool_identity_without_weekly_archive(tmp_path):
    import subprocess
    from bf_pullback_daily_store import POOLS, published_pools

    def git(*args):
        return subprocess.check_output(["git", "-C", str(tmp_path), *args]).decode().strip()

    def publish(kind, day):
        path = tmp_path / POOLS[kind]
        path.write_text("code,snapshot_date\nX," + day + "\n")
        git("add", POOLS[kind])
        git("-c", "user.name=Fixture", "-c", "user.email=test@example.com",
            "commit", "-qm", "Pool\n\nWatch-BF-Version: 0.0.3")
        return git("rev-parse", "HEAD")

    git("init", "-q")
    (tmp_path / "us").mkdir()
    base = publish("complete", "2026-12-24")
    assert list(published_pools(tmp_path)) == ["complete"]
    ref = publish("midweek", "2026-12-28")
    assert published_pools(tmp_path)["midweek"] == dict(
        kind="midweek", snapshot_date="2026-12-28", complete_ref=base, pool_ref=ref, bf_version="0.0.3")
    (tmp_path / POOLS["midweek"]).write_text("code,snapshot_date\nX,2026-12-29\n")
    assert list(published_pools(tmp_path)) == ["complete"]
