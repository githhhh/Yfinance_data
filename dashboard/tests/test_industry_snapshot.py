from datetime import date
from unittest.mock import patch

import pandas as pd
import pytest

from dashboard.services import industry_snapshot as industry


def test_wtd_uses_exact_sessions_and_one_tape():
    days = pd.to_datetime(["2026-12-24", "2026-12-28", "2026-12-29"])
    frame = pd.DataFrame({"Close": [100, 110, 500]}, index=days)
    tape = {"A": frame, "late": frame.iloc[1:], "stale": frame.iloc[::2],
            "duplicate": pd.concat([frame, frame]), "invalid": frame * 0,
            "nan": frame * float("nan"), "empty": None}
    result = industry.returns(tape, tape, date(2026, 12, 24), date(2026, 12, 28))
    assert result == {"A": pytest.approx(10)}


@pytest.mark.parametrize("mid", [False, True])
def test_complete_then_midweek_preserves_members_and_classification(tmp_path, mid):
    start, end = "2026-12-24", "2026-12-28"
    snap = {"meta": {"complete_snapshot_date": start, "midweek_snapshot_date": end,
                     "midweek_available": mid, "midweek_baseline_available": mid},
            "default_period": "MIDWEEK" if mid else "WEEKEND",
            "views": {"weekend": {"rows": [{"code": "OLD"}]}, "midweek": {"rows": [{"code": "NEW"}]}}}
    structure = {"meta": {"snapshot_date": start}, "rows": [{"code": "S", "default_visible": True}]}
    watch = {"dates": {"complete": start}, "complete": [{"code": "X", "phase": "OBSERVING"}],
             "structure": structure}
    weekly = {"complete": {"available": True, "date": start,
                           "members": {"pending": ["X"], "current": ["W"]}},
              "midweek": {"available": False}}
    sources = {"complete": {"snapshot_date": start}, "midweek": {"snapshot_date": end, "pool_ref": "ref"}}
    reference = {"meta": {"market_session": start}, "stocks": [["OLD", "Software"]]}
    with patch.object(industry, "published_pools", return_value=sources), \
         patch.object(industry, "_daily", return_value=("rs", {"IDLE"})), \
         patch.object(industry, "_weekend_structure", return_value=structure), \
         patch.object(industry, "daily_tape", side_effect=OSError("missing tape")) as tape:
        result = industry.build_industry(tmp_path, snap, weekly, watch, reference)
    assert result["base"] == ["IDLE", "OLD", "S", "W", "X"]
    assert result["industries"]["OLD"] == "Software"
    assert ("NEW" in result["current"]) is mid
    if mid:
        tape.assert_called_once_with(tmp_path, "ref")
        assert result["wtd"] == {} and result["issues"] == ["WTD"]
    else:
        tape.assert_not_called()
