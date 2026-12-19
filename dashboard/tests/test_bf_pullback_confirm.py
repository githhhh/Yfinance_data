import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dashboard.services import bf_pullback_confirm as pb


def event(code):
    return {"code": code, "sector": "Technology Services", "industry": "Packaged Software"}


class TestPullbackDisplay(unittest.TestCase):
    def test_view_keeps_removed_and_equal_total_swaps(self):
        key = ("Technology Services", "Packaged Software")
        status = pb._period({key: {"MGNI"}}, {key: {"MGNI", "U"}})
        self.assertEqual(status["groups"], [{"sector": key[0], "industry": key[1], "count": 1,
                                            "pending_count": 0, "previous_count": 2, "tickers": [
                                                {"code": "MGNI", "change": ""},
                                                {"code": "U", "change": "removed"}]}])
        self.assertEqual(pb._period({}, {key: {"U"}})["groups"][0]["count"], 0)
        self.assertTrue(pb._period({})["available"])
        self.assertFalse(pb._period()["available"])
        swap = pb._period({key: {"NEW"}}, {key: {"OLD"}})["groups"][0]
        self.assertEqual({r["change"] for r in swap["tickers"]}, {"added", "removed"})
        self.assertEqual(swap["count"], swap["previous_count"])

    def test_consumer_exact_publication_and_legal_empty(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            meta = {"complete_snapshot_date": "2026-12-04", "midweek_snapshot_date": "2026-12-10",
                    "midweek_baseline_available": True}
            source = {"schema": 1, "pending": {"complete_ref": "c", "date": "2026-12-04",
                "rows": [event("MGNI"), event("U"), event("WAIT")]}, "complete": {
                "complete_ref": "c", "baseline": {"complete_ref": "p", "date": "2026-11-27", "rows": []},
                "current": {"date": "2026-12-04", "events": []}, "previous": None},
                "midweek": {"complete_ref": "c", "midweek_ref": "m",
                            "current": {"date": "2026-12-10", "events": [event("MGNI")]},
                            "previous": {"date": "2026-12-09", "events": [event("MGNI"), event("U")]}}}
            def build():
                return pb.build_pullback_confirm_payload(root, root / pb.COMPLETE, root / pb.MIDWEEK, meta, "MIDWEEK")
            self.assertFalse(build()["complete"]["available"])
            def save():
                (root / pb.EVENTS).write_text(json.dumps(source))
            save()
            with patch.object(pb, "_publication_ref", side_effect=lambda _, path: "c" if path == pb.COMPLETE else "m"):
                result = build()
                self.assertTrue(result["complete"]["available"])
                self.assertEqual(result["complete"]["groups"], [])
                self.assertEqual(result["midweek"]["members"], {
                    "pending": ["MGNI", "U", "WAIT"], "current": ["MGNI"], "previous": ["MGNI", "U"]})
                self.assertEqual(result["complete"]["members"], {"pending": [], "current": [], "previous": None})
                self.assertEqual(result["complete"]["snapshot_industries"], {})
                self.assertEqual(result["midweek"]["snapshot_industries"],
                                 {code: "Packaged Software" for code in ("MGNI", "U", "WAIT")})
                self.assertEqual(result["midweek"]["groups"][0]["previous_count"], 2)
                self.assertEqual(result["midweek"]["groups"][0]["count"], 1)
                self.assertEqual(result["midweek"]["groups"][0]["pending_count"], 3)
                self.assertEqual(result["midweek"]["baseline_date"], "2026-12-04")
                self.assertEqual(result["complete"]["baseline_date"], "2026-11-27")
                source["midweek"]["midweek_ref"] = "stale"
                save()
                self.assertFalse(build()["midweek"]["available"])
                self.assertTrue(build()["complete"]["available"])
                source["midweek"]["midweek_ref"] = "m"
                source["midweek"]["current"]["events"].append(event("MGNI"))
                save()
                self.assertFalse(build()["midweek"]["available"])
                self.assertTrue(build()["complete"]["available"])
                source["complete"]["complete_ref"] = "stale"
                save()
                self.assertFalse(build()["complete"]["available"])

    def test_baseline_only_and_independent_complete_events(self):
        soft = ("Technology Services", "Packaged Software")
        other = ("Electronic Technology", "Semiconductors")
        status = pb._period({soft: {"NEW", "BOTH"}}, {soft: {"OLD", "BOTH"}},
                            baseline={soft: {"NEW", "BOTH", "WAIT"}, other: {"IDLE"}},
                            baseline_date="2026-11-27", kind="complete")
        self.assertEqual(status["members"], {"pending": ["BOTH", "IDLE", "NEW", "WAIT"],
                                             "current": ["BOTH", "NEW"], "previous": ["BOTH", "OLD"]})
        groups = {g["industry"]: g for g in status["groups"]}
        self.assertEqual(groups["Packaged Software"]["pending_count"], 3)
        self.assertEqual(groups["Packaged Software"]["previous_count"], 2)
        self.assertEqual(groups["Packaged Software"]["tickers"], [
            {"code": "BOTH", "change": "both_weeks"}, {"code": "NEW", "change": "current_week"},
            {"code": "OLD", "change": "previous_week"}])
        self.assertEqual(groups["Semiconductors"]["pending_count"], 1)
        self.assertEqual(groups["Semiconductors"]["count"], 0)
        self.assertEqual(groups["Semiconductors"]["tickers"], [])

    def test_snapshot_classification_uses_one_frozen_group_per_code(self):
        newer = ("Technology Services", "Packaged Software")
        older = ("Communications", "Major Telecommunications")
        same_label = ("Other sector", "Packaged Software")
        status = pb._period({newer: {"SAME"}},
                            {older: {"SAME", "OLD"}},
                            baseline={newer: {"SAME", "WAIT"}, same_label: {"OTHER"}},
                            kind="complete")
        self.assertEqual(status["snapshot_industries"], {
            "OLD": "Major Telecommunications",
            "OTHER": "Packaged Software (Other sector)",
            "SAME": "Packaged Software (Technology Services)",
            "WAIT": "Packaged Software (Technology Services)",
        })
        self.assertEqual(set(status["snapshot_industries"]),
                         set(status["members"]["pending"]) | set(status["members"]["previous"]))
