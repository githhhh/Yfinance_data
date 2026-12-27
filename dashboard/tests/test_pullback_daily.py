import unittest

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
