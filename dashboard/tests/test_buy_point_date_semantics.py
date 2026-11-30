from __future__ import annotations

import json

import pandas as pd
import pytest

from dashboard.build_static import _buy_point_date
from dashboard.services.bf_transition import _buy_point_anchor
from dashboard.field_config import DISPLAY_VALUE_MAPS
from dashboard.services.bf_midweek_review import SETUP_FILTER_OPTIONS


def _row(rule: str, price: float, extra: dict) -> dict:
    return {
        "ibd_candidate_rule": rule,
        "ibd_candidate_price": price,
        "ibd_candidate_extra": json.dumps(extra),
    }


def test_ceiling_pullback_legacy_touch_date_is_exact_when_high_never_changed():
    row = _row(
        "ceiling_pullback",
        48.21,
        {
            "pending_high": 48.21,
            "touch_high": 48.21,
            "touch_date": "2026-08-17",
            "confirm_date": "2026-09-07",
        },
    )

    assert _buy_point_date(row) == "2026-08-17"


def test_ceiling_pullback_does_not_mislabel_confirm_date_as_formation_date():
    row = _row(
        "ceiling_pullback",
        50.0,
        {
            "pending_high": 50.0,
            "touch_high": 48.21,
            "touch_date": "2026-08-17",
            "confirm_date": "2026-09-07",
        },
    )

    assert _buy_point_date(row) is None


def test_ceiling_pullback_prefers_explicit_pending_high_date():
    row = _row(
        "ceiling_pullback",
        50.0,
        {
            "pending_high": 50.0,
            "pending_high_date": "2026-08-31",
            "touch_high": 48.21,
            "touch_date": "2026-08-17",
            "confirm_date": "2026-09-07",
        },
    )

    assert _buy_point_date(row) == "2026-08-31"


def test_ma10_requires_authoritative_pending_high_date():
    legacy = _row(
        "ma10_touch_confirm",
        55.785,
        {
            "pending_high": 55.785,
            "touch_date": "2026-08-24",
            "confirm_date": "2026-09-07",
        },
    )
    authoritative = _row(
        "ma10_touch_confirm",
        55.785,
        {
            "pending_high": 55.785,
            "pending_high_date": "2026-08-31",
            "touch_date": "2026-08-24",
            "confirm_date": "2026-09-07",
        },
    )

    assert _buy_point_date(legacy) is None
    assert _buy_point_date(authoritative) == "2026-08-31"


def test_three_weeks_tight_requires_authoritative_twk_high_date():
    legacy = _row(
        "three_weeks_tight",
        68.38,
        {
            "twk_high": 68.38,
            "confirm_date": "2026-09-07",
        },
    )
    authoritative = _row(
        "three_weeks_tight",
        68.38,
        {
            "twk_high": 68.38,
            "twk_high_date": "2026-08-31",
            "confirm_date": "2026-09-07",
        },
    )

    assert _buy_point_date(legacy) is None
    assert _buy_point_date(authoritative) == "2026-08-31"


@pytest.mark.parametrize("rule", ["ceiling", "ceiling_breakout", "ceiling_reclaim"])
def test_ceiling_rules_share_resistance_date_and_provenance(rule):
    row = _row(rule, 100.0, {"confirm_date": "2026-11-23"})
    row.update(ceiling=100.0, ceiling_date="2026-08-03")
    assert _buy_point_date(row) == "2026-08-03"
    assert _buy_point_anchor(pd.Series(row)) == {
        "rule": "ceiling",
        "trigger_price": 100.0,
        "anchor_date": "2026-08-03",
        "anchor_type": "CEILING",
    }
    row["ceiling"] = 110.0
    assert _buy_point_date(row) is None
    assert _buy_point_anchor(pd.Series(row)) is None


def test_reclaim_is_available_in_setup_filters_and_display_maps():
    assert "ceiling_reclaim" in SETUP_FILTER_OPTIONS
    for field in ("ibd_candidate_rule", "ibd_entry_rule"):
        assert DISPLAY_VALUE_MAPS[field]["ceiling_reclaim"] == "Ceiling Reclaim"
