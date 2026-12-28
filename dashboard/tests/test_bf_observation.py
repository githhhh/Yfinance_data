import pytest
"""Regression protection for A/B observation; trading projection is untouched."""
from datetime import date

import pandas as pd

from dashboard.services.bf_observation import (
    build_observation_attention,
    build_observation_view,
    _price_path,
)


def row(code, *, snapshot="2026-10-09", signal=True, trigger=100, close=103,
        status="ACTIONABLE", valid=True, rule="pivot", anchor="2026-10-05"):
    return {
        "code": code, "snapshot_date": snapshot, "signal": signal,
        "ibd_candidate_rule": rule, "ibd_candidate_price": trigger,
        "ibd_candidate_extra": (
            '{"selected_pivot":{"price":' + str(trigger) +
            ',"resistance_date":"' + anchor + '","box_type":"M_BOX"}}'
        ) if rule == "pivot" else "",
        "ibd_entry_valid": valid, "ibd_entry_status": status,
        "latest_close": close, "ibd_entry_reject_reason": None,
    }


def published_row(code, **kwargs):
    """Authoritative-compatible test row for committed Pool history."""
    value = row(code, **kwargs)
    trigger, close = value["ibd_candidate_price"], value["latest_close"]
    pct = (close / trigger - 1) * 100 if trigger is not None and trigger > 0 else None
    value["current_vs_ibd_candidate_pct"] = pct
    value["ibd_entry_volume_ratio"] = 1.5
    value["volume_ratio"] = 1.2
    if value["signal"] is not True:
        value["ibd_entry_status"] = None
    elif value["ibd_entry_valid"] is not True:
        value["ibd_entry_status"] = "UNCONFIRMED"
    else:
        value["ibd_entry_status"] = (
            "BELOW_TRIGGER" if pct < 0 else "ACTIONABLE" if pct <= 5 else "EXTENDED"
        )
    return value


def test_weekend_signal_out_of_pool_remains_tracked_from_daily_prices():
    complete = pd.DataFrame([row("OUT", close=108)])
    current = pd.DataFrame([row("OTHER", snapshot="2026-10-13", trigger=50, close=52)])
    daily = {"OUT": pd.DataFrame(
        {"Close": [108, 99, 103]},
        index=pd.to_datetime(["2026-10-09", "2026-10-12", "2026-10-13"]),
    )}
    result = build_observation_view(
        complete, current, pd.DataFrame(), daily=daily, as_of=date(2026, 10, 13),
    ).set_index("code")
    out = result.loc["OUT"]
    assert out["review_a_active"]
    assert out["review_membership"] == "OUT"
    assert out["review_a_price"] == 100
    assert out["review_a_event"] == "BELOW → ZONE"
    assert out["review_a_path"] == "EXT → BELOW → ZONE"
    assert out["review_a_week_event"] == "EXT → ZONE"
    assert out["review_a_zone"] == "ZONE"
    assert out["review_a_as_of"] == "2026-10-13"
    assert out["ibd_entry_status"] == "ACTIONABLE"


def test_weekend_a_and_distinct_midweek_b_do_not_replace_each_other():
    complete = pd.DataFrame([row("BOTH", trigger=100, close=103)])
    current = pd.DataFrame([row("BOTH", snapshot="2026-10-13", trigger=120,
                                 close=115, status="UNCONFIRMED", valid=False,
                                 anchor="2026-10-13")])
    # Trade eligibility is a different projection (B UNCONFIRMED).
    trade = current.copy()
    trade["review_futu_actionable"] = False
    trade["review_watch_active"] = True
    result = build_observation_view(
        complete, current, trade,
        daily={"BOTH": pd.DataFrame({"Close": [102, 105]},
                                    index=pd.to_datetime(["2026-10-12", "2026-10-13"]))},
        as_of=date(2026, 10, 13),
    ).iloc[0]
    assert result["ibd_candidate_price"] == 100
    assert result["review_a_price"] == 100
    assert result["ibd_entry_status"] == "ACTIONABLE"
    assert result["review_b_price"] == 120
    assert result["review_b_status"] == "UNCONFIRMED"
    assert result["review_b_event"] == "NEW BP"
    assert result["review_futu_actionable"] == False


@pytest.mark.parametrize("a,b", [(1, 3), (0, None), (None, 2)])
def test_public_pullback_scores_belong_to_their_own_snapshot(a, b):
    from dashboard.build_static import _records
    from dashboard.services.bf_review_presentation import decorate_observation_view

    complete = pd.DataFrame([row("BOTH", trigger=100)])
    current = pd.DataFrame([row("BOTH", snapshot="2026-10-13", trigger=120,
                                 anchor="2026-10-13")])
    if a is not None:
        complete["pullback_dry_score"] = a
    if b is not None:
        current["pullback_dry_score"] = b
    observation = build_observation_view(
        complete, current, current.copy(), daily={}, as_of=date(2026, 10, 13)
    )
    public = _records(decorate_observation_view(
        observation, complete=complete, current=current, previous=None
    ))[0]
    assert public.get("pullback_dry_score") == a
    assert public["review_b_details"].get("pullback_dry_score") == b


def test_no_market_data_keeps_weekend_ticker_without_fabricated_changes():
    complete = pd.DataFrame([row("MISSING")])
    result = build_observation_view(
        complete, pd.DataFrame(), pd.DataFrame(),
        daily={}, as_of=date(2026, 10, 13),
    ).iloc[0]
    assert result["review_a_active"]
    assert not result["review_data_available"]
    assert result["review_change_label"] == "NO DATA"
    assert result["latest_close"] is None
    assert not result["review_has_value_change"]


def test_fallback_current_snapshot_gives_zone_but_not_fake_daily_history():
    complete = pd.DataFrame([row("S", close=107)])
    current = pd.DataFrame([row("S", snapshot="2026-10-13", close=97, signal=False)])
    result = build_observation_view(
        complete, current, pd.DataFrame(),
        daily={}, as_of=date(2026, 10, 13),
    ).iloc[0]
    assert result["review_a_zone"] == "BELOW"
    assert result["review_a_as_of"] == "2026-10-13"
    assert result["review_a_event"] == ""
    assert result["review_a_week_event"] == "EXT → BELOW"
    assert result["review_a_path"] == "BELOW"


def test_b_snapshot_does_not_keep_yesterday_buy_point():
    complete = pd.DataFrame([row("A", trigger=100)])
    previous = pd.DataFrame([row("A", snapshot="2026-10-12", trigger=120,
                                 anchor="2026-10-12")])
    current = pd.DataFrame([row("A", snapshot="2026-10-13", trigger=100,
                                 anchor="2026-10-05")])
    result = build_observation_view(
        complete, current, pd.DataFrame(), previous=previous,
        daily={}, as_of=date(2026, 10, 13),
    ).iloc[0]
    assert not result["review_b_active"]
    assert not result["review_new_buy_point"]
    # B=120 returning to Weekend A=100 is a selected-price event, not A movement.
    from dashboard.services.bf_review_presentation import decorate_observation_view
    shown = decorate_observation_view(
        result.to_frame().T, complete=complete, current=current, previous=previous
    ).iloc[0]
    assert shown["review_selected_price_event"] == "BP CHANGED"
    assert not shown["review_a_has_value_change"]
    assert shown["review_has_value_change"]
    assert not shown["review_b_active"]
    assert not shown["review_new_buy_point"]


def test_reverted_price_is_not_reannounced_on_next_snapshot():
    from dashboard.services.bf_review_presentation import decorate_observation_view
    complete = pd.DataFrame([row("STABLE", trigger=100, close=102)])
    previous = pd.DataFrame([row("STABLE", snapshot="2026-10-13", trigger=100, close=102)])
    current = pd.DataFrame([row("STABLE", snapshot="2026-10-14", trigger=100, close=102)])
    raw = build_observation_view(complete, current, pd.DataFrame(),
                                 previous=previous, daily={}, as_of=date(2026, 10, 14))
    shown = decorate_observation_view(
        raw, complete=complete, current=current, previous=previous
    ).iloc[0]
    assert shown["review_selected_price_event"] == ""
    assert not shown["review_has_value_change"]


def test_pool_reentry_requires_previous_snapshot_and_shows_zone():
    complete = pd.DataFrame([row("REENTRY")])
    previous = pd.DataFrame([row("OTHER", snapshot="2026-10-12", trigger=30)])
    current = pd.DataFrame([row("REENTRY", snapshot="2026-10-13", signal=False,
                                 close=102)])
    daily = {"REENTRY": pd.DataFrame({"Close": [102]},
                index=pd.to_datetime(["2026-10-13"]))}
    result = build_observation_view(
        complete, current, pd.DataFrame(), previous=previous,
        daily=daily, as_of=date(2026, 10, 13),
    )
    reentry = result.set_index("code").loc["REENTRY"]
    assert reentry["review_membership_event"] == "OUT → IN"
    assert reentry["review_a_zone"] == "ZONE"
    events = build_observation_attention(
        current, complete, pd.DataFrame(), previous=previous, daily=daily,
        as_of=date(2026, 10, 13),
    )
    # Pool re-entry remains a dashboard fact; it is not a Telegram entry
    # opportunity unless the fixed weekend price zone really changes.
    assert events == []


def test_unconfirmed_weekend_zone_never_auto_confirms():
    complete = pd.DataFrame([row("UNC", valid=False, status="UNCONFIRMED")])
    current = pd.DataFrame([row("UNC", snapshot="2026-10-13", signal=False,
                                 close=102)])
    result = build_observation_view(
        complete, current, pd.DataFrame(), daily={},
        as_of=date(2026, 10, 13),
    ).iloc[0]
    assert result["review_a_zone"] == "ZONE"
    assert result["ibd_entry_status"] == "UNCONFIRMED"


def test_daily_rebased_against_weekend_snapshot_fails_closed():
    weekend = row("SPLIT", trigger=100, close=105)
    daily = pd.DataFrame(
        {"Close": [52.5, 53.0]},
        index=pd.to_datetime(["2026-10-09", "2026-10-13"]),
    )
    result = _price_path(weekend, None, daily, as_of=date(2026, 10, 13))
    assert result["close"] is None
    assert result["latest_event"] == ""


def test_previous_day_unchanged_does_not_repeat_old_price_event():
    complete = pd.DataFrame([row("STALE", trigger=100, close=108)])
    previous = pd.DataFrame([row("STALE", snapshot="2026-10-12", signal=False, close=99)])
    current = pd.DataFrame([row("STALE", snapshot="2026-10-13", signal=False, close=99)])
    daily = {"STALE": pd.DataFrame({"Close": [108, 99]},
             index=pd.to_datetime(["2026-10-09", "2026-10-12"]))}
    events = build_observation_attention(
        current, complete, pd.DataFrame(), previous=previous,
        daily=daily, as_of=date(2026, 10, 13),
    )
    assert events == []


def test_stable_b_with_unconfirmed_entry_still_tracks_price_zone_movement():
    complete = pd.DataFrame([row("ABC", trigger=100)])
    previous = pd.DataFrame([row("ABC", snapshot="2026-10-12", trigger=120,
                                 close=121, valid=False, status="UNCONFIRMED",
                                 anchor="2026-10-12")])
    current = pd.DataFrame([row("ABC", snapshot="2026-10-13", trigger=120,
                                close=127, valid=False, status="UNCONFIRMED",
                                anchor="2026-10-12")])
    result = build_observation_view(
        complete, current, pd.DataFrame(), previous=previous, daily={},
        as_of=date(2026, 10, 13),
    ).iloc[0]
    assert result["review_b_event"] == "ZONE → EXT"
    assert result["review_b_status"] == "UNCONFIRMED"
    assert result["review_b_zone"] == "EXT"


def test_daily_loader_reads_production_split_pickle_and_actual_trade_date(tmp_path):
    import pickle
    from dashboard.services.bf_observation import load_daily_snapshot

    pkl_dir = tmp_path / "results_pkl"
    pkl_dir.mkdir()
    us_dates = pd.to_datetime(["2026-10-09", "2026-10-13"]).tz_localize("US/Eastern")
    content = {"LIVE": pd.DataFrame({"Close": [105.0, 102.4]}, index=us_dates).to_dict("split")}
    with (pkl_dir / "stock_data_141026_1d.pkl").open("wb") as handle:
        pickle.dump(content, handle)
    snapshot = load_daily_snapshot(tmp_path, window_date=date(2026, 10, 14))
    assert set(snapshot) == {"LIVE"}
    assert snapshot["LIVE"]["Close"].iloc[-1] == 102.4
    assert str(snapshot["LIVE"].index[-1].date()) == "2026-10-13"
    assert load_daily_snapshot(tmp_path, window_date=date(2026, 10, 13)) == {}


def test_previous_midweek_uses_committed_same_week_snapshot_not_current(tmp_path):
    import subprocess
    from dashboard.services.bf_observation import load_previous_midweek

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "ci@example.invalid"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "CI"], cwd=tmp_path, check=True)
    pool = tmp_path / "us" / "breakout_follow_pool_midweek.csv"
    pool.parent.mkdir()
    for market_date in ["2026-10-12", "2026-10-13", "2026-10-14"]:
        pd.DataFrame([published_row("HISTORY", snapshot=market_date)]).to_csv(pool, index=False)
        subprocess.run(["git", "add", "us/breakout_follow_pool_midweek.csv"], cwd=tmp_path, check=True)
        subprocess.run(["git", "commit", "-qm", market_date], cwd=tmp_path, check=True)
    previous = load_previous_midweek(tmp_path, date(2026, 10, 14))
    assert previous is not None
    assert previous.iloc[0]["snapshot_date"] == "2026-10-13"
    assert load_previous_midweek(tmp_path, date(2026, 10, 12)) is None


def test_prior_trading_day_found_past_twenty_same_day_commits(tmp_path):
    import subprocess
    from dashboard.services.bf_observation import load_previous_midweek
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "ci@example.invalid"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "CI"], cwd=tmp_path, check=True)
    pool = tmp_path / "us" / "breakout_follow_pool_midweek.csv"
    pool.parent.mkdir()
    pd.DataFrame([published_row("OLD", snapshot="2026-10-14")]).to_csv(pool, index=False)
    subprocess.run(["git", "add", "us/breakout_follow_pool_midweek.csv"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-qm", "previous day"], cwd=tmp_path, check=True)
    for number in range(22):
        pd.DataFrame([published_row("LATEST", snapshot="2026-10-15", trigger=100 + number)]).to_csv(
            pool, index=False
        )
        subprocess.run(["git", "add", "us/breakout_follow_pool_midweek.csv"], cwd=tmp_path, check=True)
        subprocess.run(["git", "commit", "-qm", "current day revision"], cwd=tmp_path, check=True)

    previous = load_previous_midweek(tmp_path, date(2026, 10, 15))
    assert previous is not None
    # Same-date Git revisions are not independent comparison boundaries.
    # Scan through all 22 revisions to the last distinct market date.
    assert previous.iloc[0]["snapshot_date"] == "2026-10-14"
    assert previous.iloc[0]["code"] == "OLD"


def test_corrupt_latest_git_history_fails_closed_instead_of_using_older_day(tmp_path):
    import subprocess
    from dashboard.services.bf_observation import load_previous_midweek
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "ci@example.invalid"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "CI"], cwd=tmp_path, check=True)
    pool = tmp_path / "us" / "breakout_follow_pool_midweek.csv"
    pool.parent.mkdir()
    pd.DataFrame([published_row("SAFE", snapshot="2026-10-14")]).to_csv(pool, index=False)
    subprocess.run(["git", "add", "us/breakout_follow_pool_midweek.csv"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-qm", "older valid"], cwd=tmp_path, check=True)
    pool.write_text("code,signal,latest_close\nBROKEN,True,102\n", encoding="utf-8")
    subprocess.run(["git", "add", "us/breakout_follow_pool_midweek.csv"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-qm", "newer invalid"], cwd=tmp_path, check=True)
    assert load_previous_midweek(tmp_path, date(2026, 10, 16)) is None


def test_invalid_prior_signal_price_does_not_forge_a_buy_point_change(tmp_path):
    import subprocess
    from dashboard.services.bf_observation import load_previous_midweek
    from dashboard.services.bf_review_presentation import decorate_observation_view

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "ci@example.invalid"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "CI"], cwd=tmp_path, check=True)
    pool = tmp_path / "us" / "breakout_follow_pool_midweek.csv"
    pool.parent.mkdir()
    stale = published_row("B", snapshot="2026-10-14", trigger=120)
    stale["ibd_candidate_price"] = None
    pd.DataFrame([stale]).to_csv(pool, index=False)
    subprocess.run(["git", "add", "us/breakout_follow_pool_midweek.csv"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-qm", "previous corrupted signal"], cwd=tmp_path, check=True)
    assert load_previous_midweek(tmp_path, date(2026, 10, 15)) is None

    weekend = pd.DataFrame([row("A", snapshot="2026-10-09", trigger=100)])
    current = pd.DataFrame([row("B", snapshot="2026-10-15", trigger=120)])
    raw = build_observation_view(
        weekend, current, current, previous=None, daily={},
        as_of=date(2026, 10, 15),
    )
    displayed = decorate_observation_view(
        raw, complete=weekend, current=current, previous=None,
    ).set_index("code").loc["B"]
    assert displayed["review_b_display_event"] == "SNAPSHOT"
    assert not displayed["review_b_has_value_change"]
    assert not displayed["review_has_value_change"]


def test_invalid_prior_confirmation_cannot_create_status_change(tmp_path):
    import subprocess
    from dashboard.services.bf_observation import load_previous_midweek

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "ci@example.invalid"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "CI"], cwd=tmp_path, check=True)
    pool = tmp_path / "us" / "breakout_follow_pool_midweek.csv"
    pool.parent.mkdir()
    old = published_row("B", snapshot="2026-10-14", trigger=120)
    old["ibd_entry_status"] = ""
    pd.DataFrame([old]).to_csv(pool, index=False)
    subprocess.run(["git", "add", "us/breakout_follow_pool_midweek.csv"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-qm", "previous invalid status"], cwd=tmp_path, check=True)
    assert load_previous_midweek(tmp_path, date(2026, 10, 15)) is None


def test_no_yesterday_bar_never_invents_latest_daily_transition():
    complete = pd.DataFrame([row("GAP", trigger=100, close=108)])
    # 10/12 was an open US trading day, but it is absent from the PKL.
    daily = pd.DataFrame({"Close": [108, 97]},
                         index=pd.to_datetime(["2026-10-09", "2026-10-13"]))
    path = _price_path(complete.iloc[0], None, daily, as_of=date(2026, 10, 13))
    assert path["zone"] == "BELOW_BUY_POINT"
    assert path["week_event"] == "EXT → BELOW"
    assert path["latest_event"] == ""


def test_first_midweek_observation_is_weekend_net_not_latest_change():
    complete = pd.DataFrame([row("MON", trigger=100, close=108)])
    daily = pd.DataFrame({"Close": [108, 97]},
                         index=pd.to_datetime(["2026-10-09", "2026-10-12"]))
    path = _price_path(complete.iloc[0], None, daily, as_of=date(2026, 10, 12))
    assert path["latest_event"] == ""
    assert path["week_event"] == "EXT → BELOW"


def test_nonconsecutive_same_week_daily_bars_still_produce_latest_change():
    weekend = row("GAP", close=108)
    daily = pd.DataFrame(
        {"Close": [108, 97, 103]},
        index=pd.to_datetime(["2026-10-09", "2026-10-12", "2026-10-15"]),
    )
    result = _price_path(weekend, None, daily, as_of=date(2026, 10, 15))
    assert result["latest_event"] == "BELOW → ZONE"
    assert result["week_event"] == "EXT → ZONE"
    assert result["path"] == "EXT → BELOW → ZONE"
    assert result["as_of"] == "2026-10-15"


def test_previous_snapshot_is_comparison_boundary_even_with_intermediate_daily_k():
    complete = pd.DataFrame([row("A", close=108)])
    previous = pd.DataFrame([
        row("A", snapshot="2026-10-12", close=97, signal=False),
    ])
    current = pd.DataFrame([
        row("A", snapshot="2026-10-15", close=104, signal=False),
    ])
    # Tue/Wed bars are real, but this run compares the last published snapshot
    # on Monday with the current Thursday state.
    daily = {"A": pd.DataFrame(
        {"Close": [108, 97, 108, 103, 104]},
        index=pd.to_datetime([
            "2026-10-09", "2026-10-12", "2026-10-13",
            "2026-10-14", "2026-10-15",
        ]),
    )}
    result = build_observation_view(
        complete, current, pd.DataFrame(),
        previous=previous, daily=daily, as_of=date(2026, 10, 15),
    ).iloc[0]
    assert result["review_a_event"] == "BELOW → ZONE"
    assert result["review_a_week_event"] == "EXT → ZONE"
    events = build_observation_attention(
        current, complete, pd.DataFrame(),
        previous=previous, daily=daily, as_of=date(2026, 10, 15),
    )
    assert [event["event"] for event in events
            if event["source"] == "WEEKEND"] == ["BELOW → ZONE"]


def test_previous_and_current_same_week_pool_close_work_without_daily_pkl():
    complete = pd.DataFrame([row("POOL", close=108)])
    previous = pd.DataFrame([
        row("POOL", snapshot="2026-10-12", close=97, signal=False),
    ])
    current = pd.DataFrame([
        row("POOL", snapshot="2026-10-15", close=103, signal=False),
    ])
    view = build_observation_view(
        complete, current, pd.DataFrame(),
        previous=previous, daily={}, as_of=date(2026, 10, 15),
    ).iloc[0]
    assert view["review_a_event"] == "BELOW → ZONE"
    assert view["review_a_path"] == "BELOW → ZONE"
    assert view["review_a_zone"] == "ZONE"


def test_previous_midweek_snapshot_from_different_week_never_generates_transition():
    complete = pd.DataFrame([row("CROSS", close=108)])
    previous = pd.DataFrame([
        row("CROSS", snapshot="2026-10-08", close=97, signal=False),
    ])
    current = pd.DataFrame([
        row("CROSS", snapshot="2026-10-12", close=103, signal=False),
    ])
    view = build_observation_view(
        complete, current, pd.DataFrame(),
        previous=previous, daily={}, as_of=date(2026, 10, 12),
    ).iloc[0]
    assert view["review_a_event"] == ""
    assert view["review_a_week_event"] == "EXT → ZONE"
    assert view["review_membership_event"] == ""


def test_missing_intermediate_bars_never_invent_multiple_transitions():
    complete = pd.DataFrame([row("SPARSE", close=108)])
    previous = pd.DataFrame([
        row("SPARSE", snapshot="2026-10-12", close=97, signal=False),
    ])
    current = pd.DataFrame([
        row("SPARSE", snapshot="2026-10-15", close=103, signal=False),
    ])
    view = build_observation_view(
        complete, current, pd.DataFrame(),
        previous=previous, daily={}, as_of=date(2026, 10, 15),
    ).iloc[0]
    assert view["review_a_path"] == "BELOW → ZONE"
    assert view["review_a_event"] == "BELOW → ZONE"
    assert "EXT" not in view["review_a_path"]


def test_telegram_weekend_only_price_returns_to_zone_with_original_confirmation():
    complete = pd.DataFrame([
        row("RECLAIM", close=97, status="UNCONFIRMED", valid=False),
        row("CHASING", close=103, valid=True),
        row("FALL", close=103, valid=True),
    ])
    previous = pd.DataFrame([
        row("RECLAIM", snapshot="2026-10-12", close=98, signal=False),
        row("CHASING", snapshot="2026-10-12", close=104, signal=False),
        row("FALL", snapshot="2026-10-12", close=102, signal=False),
    ])
    current = pd.DataFrame([
        row("RECLAIM", snapshot="2026-10-15", close=102, signal=False),
        row("CHASING", snapshot="2026-10-15", close=107, signal=False),
        row("FALL", snapshot="2026-10-15", close=98, signal=False),
    ])
    events = build_observation_attention(
        current, complete, pd.DataFrame(), previous=previous, daily={},
        as_of=date(2026, 10, 15),
    )
    assert len(events) == 1
    assert events[0]["code"] == "RECLAIM"
    assert events[0]["event"] == "BELOW → ZONE"
    assert events[0]["zone"] == "ZONE"
    assert events[0]["status"] == "UNCONFIRMED"
    assert events[0]["membership"] == "IN"


def test_telegram_midweek_only_new_independent_in_zone_buy_points():
    complete = pd.DataFrame([row("SEED", signal=False)])
    previous = pd.DataFrame([
        row("UPDATE", snapshot="2026-10-12", trigger=110, anchor="2026-10-12"),
        row("CHANGED", snapshot="2026-10-12", trigger=110, anchor="2026-10-12"),
    ])
    current = pd.DataFrame([
        row("NEW", snapshot="2026-10-15", trigger=100, close=102,
            status="UNCONFIRMED", valid=False),
        row("NEWEXT", snapshot="2026-10-15", trigger=100, close=108),
        row("UPDATE", snapshot="2026-10-15", trigger=112, close=113,
            anchor="2026-10-12"),
        row("CHANGED", snapshot="2026-10-15", trigger=105, close=106,
            anchor="2026-10-15"),
    ])
    events = build_observation_attention(
        current, complete, current, previous=previous, daily={},
        as_of=date(2026, 10, 15),
    )
    assert {event["code"] for event in events} == {"NEW", "UPDATE", "CHANGED"}
    for event in events:
        assert event["event"] == "NEW BP"
        assert event["zone"] == "ZONE"
        assert event["status"] in {"ACTIONABLE", "UNCONFIRMED"}


def test_telegram_does_not_repeat_stale_weekend_price_and_ignores_pool_only_transitions():
    complete = pd.DataFrame([row("S", close=97)])
    previous = pd.DataFrame([row("S", snapshot="2026-10-12", close=98, signal=False)])
    current = pd.DataFrame([row("S", snapshot="2026-10-15", close=102, signal=False)])
    daily = {"S": pd.DataFrame(
        {"Close": [97, 102]},
        index=pd.to_datetime(["2026-10-09", "2026-10-12"]),
    )}
    # No later market candle: the actual latest observed bar is from 10/12.
    events = build_observation_attention(
        current, complete, pd.DataFrame(), previous=previous,
        daily=daily, as_of=date(2026, 10, 15),
    )
    # The dated current Pool close (10/15) legitimately supplies this observation.
    assert len(events) == 1
    assert events[0]["as_of"] == "2026-10-15"


def test_midweek_telegram_act_requires_both_actionable_status_and_valid_resolver():
    complete = pd.DataFrame([row("SEED", signal=False)])
    current = pd.DataFrame([
        row("GOOD", snapshot="2026-10-15", trigger=100, close=102,
            status="ACTIONABLE", valid=True),
        row("BAD", snapshot="2026-10-15", trigger=100, close=102,
            status="ACTIONABLE", valid=False),
        row("WAIT", snapshot="2026-10-15", trigger=100, close=102,
            status="UNCONFIRMED", valid=False),
    ])
    events = build_observation_attention(
        current, complete, current, previous=None, daily={},
        as_of=date(2026, 10, 15),
    )
    statuses = {event["code"]: event["status"] for event in events}
    assert statuses == {
        "GOOD": "ACTIONABLE",
        "BAD": "UNCONFIRMED",
        "WAIT": "UNCONFIRMED",
    }


def test_multi_box_same_price_is_valid_selected_buy_point():
    from dashboard.services.bf_review_presentation import decorate_observation_view
    candidate = row("SN", snapshot="2026-10-20", trigger=194.54, close=198.72)
    candidate["ibd_candidate_extra"] = (
        '{"pivot_candidates":['
        '{"box_type":"M_BOX","resistance_date":"2026-10-19","price":194.54},'
        '{"box_type":"S_BOX","resistance_date":"2026-10-19","price":194.54}]}'
    )
    current = pd.DataFrame([candidate])
    raw = build_observation_view(
        pd.DataFrame(), current, current, daily={}, as_of=date(2026, 10, 20),
    )
    actual = decorate_observation_view(
        raw, complete=pd.DataFrame(), current=current, previous=None,
    ).iloc[0]
    assert actual["review_b_active"]
    assert actual["review_b_display_event"] == "SNAPSHOT"
    assert actual["review_new_buy_point"]
    assert actual["review_b_price"] == 194.54
    assert actual["review_new_buy_point_zone"] == "BUY_ZONE"


def test_dual_buy_point_statuses_remain_independent():
    from dashboard.services.bf_review_presentation import decorate_observation_view
    weekend = row("TALO", snapshot="2026-10-16", trigger=17.005, close=17.77,
                  anchor="2026-10-12", status="ACTIONABLE")
    midweek = row("TALO", snapshot="2026-10-20", trigger=17.92, close=18.05,
                  anchor="2026-10-19", status="ACTIONABLE")
    complete, current = pd.DataFrame([weekend]), pd.DataFrame([midweek])
    raw = build_observation_view(
        complete, current, pd.DataFrame(), daily={}, as_of=date(2026, 10, 20),
    )
    actual = decorate_observation_view(
        raw, complete=complete, current=current, previous=None,
    ).iloc[0]
    assert actual["ibd_entry_status"] == "EXTENDED"
    assert actual["review_b_status"] == "ACTIONABLE"
    assert actual["review_new_buy_point"]
    assert actual["review_a_price"] == 17.005
    assert actual["review_b_price"] == 17.92


def test_daily_candles_after_as_of_are_excluded():
    weekend = row("CLIP", snapshot="2026-10-16", trigger=100, close=101)
    midweek = row("CLIP", snapshot="2026-10-20", signal=False, close=103)
    daily = {"CLIP": pd.DataFrame(
        {"Close": [101, 103, 120]},
        index=pd.to_datetime(["2026-10-16", "2026-10-20", "2026-10-21"]),
    )}
    actual = build_observation_view(
        pd.DataFrame([weekend]), pd.DataFrame([midweek]), pd.DataFrame(),
        daily=daily, as_of=date(2026, 10, 20),
    ).iloc[0]
    assert actual["latest_close"] == 103
    assert actual["review_a_as_of"] == "2026-10-20"
    assert actual["ibd_entry_status"] == "ACTIONABLE"


def test_midweek_b_selected_price_change_is_reported_even_if_status_unchanged():
    from dashboard.services.bf_review_presentation import decorate_observation_view
    weekend = pd.DataFrame([row("OTHER", snapshot="2026-10-16")])
    first = row("REVISED", snapshot="2026-10-19", trigger=100, close=102,
                anchor="2026-10-19")
    changed = row("REVISED", snapshot="2026-10-20", trigger=101, close=103,
                  anchor="2026-10-19")
    base = pd.DataFrame([changed])
    raw = build_observation_view(weekend, base, base, as_of=date(2026, 10, 20))
    result = decorate_observation_view(
        raw, complete=weekend, current=base, previous=pd.DataFrame([first])
    ).set_index("code").loc["REVISED"]
    assert result["review_new_buy_point"]
    assert result["review_b_display_event"] == "BP CHANGED"
    assert result["review_b_has_value_change"]
    assert result["review_new_buy_point_zone"] == "BUY_ZONE"


def test_no_prior_midweek_snapshot_must_not_repeat_new_event():
    from dashboard.services.bf_review_presentation import decorate_observation_view
    weekend = pd.DataFrame([row("OTHER", snapshot="2026-10-16")])
    current = pd.DataFrame([row("B", snapshot="2026-10-21", trigger=100,
                                close=103, anchor="2026-10-19")])
    raw = build_observation_view(weekend, current, current, as_of=date(2026, 10, 21))
    result = decorate_observation_view(
        raw, complete=weekend, current=current, previous=None
    ).set_index("code").loc["B"]
    assert result["review_new_buy_point"]
    assert result["review_b_display_event"] == "SNAPSHOT"
    assert result["review_b_display_basis"] == "UNAVAILABLE"
    assert result["review_new_buy_point_zone"] == "BUY_ZONE"
    assert not result["review_b_has_value_change"]


def test_same_price_different_pivot_box_does_not_create_b():
    from dashboard.services.bf_review_presentation import decorate_observation_view
    # Different Pivot boxes at one selected price must never fabricate B.
    weekend_row = row("BOX", snapshot="2026-10-16", trigger=100,
                      close=101, anchor="2026-10-15")
    current_row = row("BOX", snapshot="2026-10-19", trigger=100,
                      close=102, anchor="2026-10-15")
    current_row["ibd_candidate_extra"] = (
        '{"selected_pivot":{"price":100,"resistance_date":"2026-10-15",'
        '"box_type":"S_BOX"}}'
    )
    wk, mid = pd.DataFrame([weekend_row]), pd.DataFrame([current_row])
    raw = build_observation_view(wk, mid, mid, as_of=date(2026, 10, 19))
    result = decorate_observation_view(
        raw, complete=wk, current=mid, previous=None
    ).iloc[0]
    assert not result["review_b_active"]
    assert not result["review_new_buy_point"]
    assert result["review_a_price"] == 100


def test_different_price_is_new_despite_missing_weekend_structure_metadata():
    from dashboard.services.bf_review_presentation import decorate_observation_view
    weekend_row = row("UNK", snapshot="2026-10-16", trigger=100, close=101,
                      anchor="2026-10-15")
    weekend_row["ibd_candidate_extra"] = "{}"  # weekend identity unknown
    now = row("UNK", snapshot="2026-10-19", trigger=110, close=112,
              anchor="2026-10-19")
    w, m = pd.DataFrame([weekend_row]), pd.DataFrame([now])
    raw = build_observation_view(w, m, m, as_of=date(2026, 10, 19))
    result = decorate_observation_view(
        raw, complete=w, current=m, previous=None, first_midweek_snapshot=True,
    ).iloc[0]
    assert result["review_new_buy_point"]
    assert result["review_b_has_value_change"]
    assert result["review_b_display_event"] == "NEW BP"


def test_previous_was_weekend_anchor_today_first_distinct_b_is_new_not_changed():
    from dashboard.services.bf_review_presentation import decorate_observation_view
    wk = row("SWITCH", snapshot="2026-10-16", trigger=100, close=102,
             anchor="2026-10-15")
    yesterday = row("SWITCH", snapshot="2026-10-19", trigger=100, close=103,
                    anchor="2026-10-15")
    today = row("SWITCH", snapshot="2026-10-20", trigger=105, close=106,
                anchor="2026-10-20")
    complete, current, previous = (
        pd.DataFrame([wk]), pd.DataFrame([today]), pd.DataFrame([yesterday])
    )
    raw = build_observation_view(
        complete, current, current, previous=previous,
        as_of=date(2026, 10, 20),
    )
    actual = decorate_observation_view(
        raw, complete=complete, current=current, previous=previous
    ).iloc[0]
    assert actual["review_new_buy_point"]
    assert actual["review_b_display_event"] == "NEW BP"
    assert actual["review_b_display_basis"] == "PREVIOUS_SNAPSHOT"
    assert actual["review_b_has_value_change"]


def test_missing_pool_row_must_not_forge_review_now_event_from_daily_bar():
    from dashboard.services.bf_review_presentation import decorate_observation_view
    complete = pd.DataFrame([row("GABC", snapshot="2026-10-16",
                                 trigger=100, close=102)])
    previous = pd.DataFrame([row("OTHER", snapshot="2026-10-19")])
    current = pd.DataFrame([row("OTHER", snapshot="2026-10-20")])
    daily = {"GABC": pd.DataFrame(
        {"Close": [99, 102]},
        index=pd.to_datetime(["2026-10-19", "2026-10-20"]),
    )}
    raw = build_observation_view(
        complete, current, current, previous=previous, daily=daily,
        as_of=date(2026, 10, 20),
    )
    # Legacy daily price path still exists for visual observation, but cannot
    # invent a Review Now delta when neither published Pool has this ticker.
    assert raw.set_index("code").loc["GABC", "review_a_event"] == "BELOW → ZONE"
    actual = decorate_observation_view(
        raw, complete=complete, current=current, previous=previous
    ).set_index("code").loc["GABC"]
    assert actual["review_membership"] == "OUT"
    assert actual["review_a_event"] == ""
    assert not actual["review_a_has_value_change"]
    assert not actual["review_has_value_change"]


def test_stable_below_weekend_anchor_stays_in_cumulative_not_review_now():
    from dashboard.services.bf_review_presentation import decorate_observation_view
    weekend = pd.DataFrame([row("BSVN", snapshot="2026-10-16",
                                trigger=100, close=103)])
    previous = pd.DataFrame([row("BSVN", snapshot="2026-10-20",
                                 signal=False, trigger=100, close=98)])
    current = pd.DataFrame([row("BSVN", snapshot="2026-10-21",
                                signal=False, trigger=100, close=98)])
    raw = build_observation_view(
        weekend, current, current, previous=previous,
        as_of=date(2026, 10, 21), daily={},
    )
    assert bool(raw.iloc[0]["review_a_has_value_change"]), "Legacy cumulative remains unchanged"
    view = decorate_observation_view(
        raw, complete=weekend, current=current, previous=previous,
    ).iloc[0]
    assert view["review_a_week_event"] == "ZONE → BELOW"
    assert view["review_weekend_buy_point_change"] == "BELOW_BUY_POINT"
    assert view["review_a_event"] == ""
    assert not view["review_a_has_value_change"]
    assert not view["review_has_value_change"]


def test_return_to_weekend_zone_is_daily_change_not_cumulative_weekend_change():
    from dashboard.services.bf_review_presentation import decorate_observation_view

    weekend = pd.DataFrame([row("BACK", snapshot="2026-10-16",
                                trigger=100, close=102)])
    previous = pd.DataFrame([row("BACK", snapshot="2026-10-20",
                                 signal=False, trigger=100, close=98)])
    current = pd.DataFrame([row("BACK", snapshot="2026-10-21",
                                signal=False, trigger=100, close=102)])
    raw = build_observation_view(
        weekend, current, current, previous=previous,
        as_of=date(2026, 10, 21), daily={},
    )
    assert raw.iloc[0]["review_weekend_buy_point_change"] == "ENTERED_BUY_ZONE", (
        "Legacy replay's focus is yesterday, not the Weekend baseline"
    )
    view = decorate_observation_view(
        raw, complete=weekend, current=current, previous=previous,
    ).iloc[0]
    assert view["review_a_event"] == "BELOW → ZONE"
    assert view["review_a_week_event"] == ""
    assert view["review_a_has_value_change"] and view["review_has_value_change"]
    assert view["review_weekend_buy_point_change"] == "UNCHANGED", (
        "What Changed is cumulative vs fixed Weekend, so no group membership"
    )


def test_intraday_movement_into_new_weekend_zone_keeps_cumulative_group():
    from dashboard.services.bf_review_presentation import decorate_observation_view

    weekend = pd.DataFrame([row("TWO", snapshot="2026-10-16",
                                trigger=100, close=102)])
    previous = pd.DataFrame([row("TWO", snapshot="2026-10-20",
                                 signal=False, trigger=100, close=99)])
    current = pd.DataFrame([row("TWO", snapshot="2026-10-21",
                                signal=False, trigger=100, close=107)])
    raw = build_observation_view(
        weekend, current, current, previous=previous,
        as_of=date(2026, 10, 21), daily={},
    )
    view = decorate_observation_view(
        raw, complete=weekend, current=current, previous=previous,
    ).iloc[0]
    assert view["review_a_event"] == "BELOW → EXT"
    assert view["review_a_week_event"] == "ZONE → EXT"
    assert view["review_weekend_buy_point_change"] == "BECAME_EXTENDED"
    assert view["review_a_has_value_change"]


def test_new_weekend_move_still_enters_review_now():
    from dashboard.services.bf_review_presentation import decorate_observation_view
    weekend = pd.DataFrame([row("TMO", snapshot="2026-10-16",
                                trigger=100, close=101)])
    previous = pd.DataFrame([row("TMO", snapshot="2026-10-20",
                                 signal=False, trigger=100, close=98)])
    current = pd.DataFrame([row("TMO", snapshot="2026-10-21",
                                signal=False, trigger=100, close=102)])
    raw = build_observation_view(
        weekend, current, current, previous=previous,
        as_of=date(2026, 10, 21), daily={},
    )
    view = decorate_observation_view(
        raw, complete=weekend, current=current, previous=previous,
    ).iloc[0]
    assert view["review_a_event"] == "BELOW → ZONE"
    assert view["review_a_has_value_change"]
    assert view["review_has_value_change"]


def test_first_published_midweek_after_monday_holiday_uses_weekend_snapshot():
    from dashboard.services.bf_review_presentation import decorate_observation_view
    weekend = pd.DataFrame([row("SEED", snapshot="2026-09-04",
                                trigger=100, close=103)])
    current = pd.DataFrame([
        row("SEED", snapshot="2026-09-08", trigger=100,
            close=98, signal=False),
        row("FIRST_B", snapshot="2026-09-08", trigger=120,
            close=122, anchor="2026-09-08"),
    ])
    raw = build_observation_view(
        weekend, current, current,
        as_of=date(2026, 9, 8), daily={},
    )
    view = decorate_observation_view(
        raw, complete=weekend, current=current, previous=None,
        first_midweek_snapshot=True,
    ).set_index("code")
    assert view.loc["SEED", "review_a_week_event"] == "ZONE → BELOW"
    assert bool(view.loc["SEED", "review_a_has_value_change"])
    assert bool(view.loc["FIRST_B", "review_new_buy_point"])
    assert view.loc["FIRST_B", "review_b_display_event"] == "NEW BP"
    assert view.loc["FIRST_B", "review_b_display_basis"] == "WEEKEND"


def test_same_price_previous_multi_box_is_current_not_an_unknown_event():
    from dashboard.services.bf_review_presentation import decorate_observation_view
    weekend = pd.DataFrame([row("OTHER", snapshot="2026-10-16")])
    yesterday = row("HISTORY", snapshot="2026-10-19", trigger=100,
                    close=103, anchor="2026-10-19")
    yesterday["ibd_candidate_extra"] = (
        '{"pivot_candidates":['
        '{"box_type":"S_BOX","price":100,"resistance_date":"2026-10-19"},'
        '{"box_type":"M_BOX","price":100,"resistance_date":"2026-10-19"}]}'
    )
    today = row("HISTORY", snapshot="2026-10-20", trigger=100,
                close=104, anchor="2026-10-19")
    current, previous = pd.DataFrame([today]), pd.DataFrame([yesterday])
    raw = build_observation_view(
        weekend, current, current, previous=previous,
        as_of=date(2026, 10, 20), daily={},
    )
    actual = decorate_observation_view(
        raw, complete=weekend, current=current, previous=previous,
    ).set_index("code").loc["HISTORY"]
    assert actual["review_b_active"]
    assert actual["review_new_buy_point"]
    assert actual["review_new_buy_point_zone"] == "BUY_ZONE"
    assert actual["review_b_display_event"] == "CURRENT"
    assert not actual["review_b_has_value_change"], "Same selected price stays stable"
    assert not actual["review_has_value_change"]



def test_weekend_and_midweek_price_identity_ignores_strategy_metadata():
    from dashboard.services.bf_review_presentation import decorate_observation_view
    weekend = row("CROSS", snapshot="2026-10-16", trigger=100, close=102)
    weekend["ibd_candidate_extra"] = "{}"
    midweek = row("CROSS", snapshot="2026-10-19", trigger=100, close=103,
                  rule="ceiling_pullback")
    complete, current = pd.DataFrame([weekend]), pd.DataFrame([midweek])
    raw = build_observation_view(
        complete, current, current, as_of=date(2026, 10, 19),
    )
    view = decorate_observation_view(
        raw, complete=complete, current=current, previous=None,
    ).iloc[0]
    assert view["review_a_active"]
    assert not view["review_b_active"]
    assert not view["review_new_buy_point"]
    assert view["review_a_price"] == 100
    assert view["ibd_entry_status"] in {"ACTIONABLE", "UNCONFIRMED", "EXTENDED", "BELOW_TRIGGER"}


def test_price_changed_with_same_structure_is_midweek_point():
    from dashboard.services.bf_review_presentation import decorate_observation_view
    wk = row("PRICE", snapshot="2026-10-16", trigger=100, close=102,
             anchor="2026-10-15")
    now = row("PRICE", snapshot="2026-10-19", trigger=103, close=104,
              anchor="2026-10-15")
    complete, current = pd.DataFrame([wk]), pd.DataFrame([now])
    raw = build_observation_view(complete, current, current, as_of=date(2026, 10, 19))
    view = decorate_observation_view(
        raw, complete=complete, current=current, previous=None,
        first_midweek_snapshot=True,
    ).iloc[0]
    assert view["review_a_active"] and view["review_b_active"]
    assert view["review_a_price"] == 100
    assert view["review_b_price"] == 103
    assert view["review_new_buy_point"]
    assert view["review_b_display_event"] == "NEW BP"



def test_first_published_tuesday_midweek_compares_to_weekend_not_unpublished_daily():
    """Skipped task days do not erase the first-published comparison boundary."""
    from dashboard.services.bf_review_presentation import decorate_observation_view

    weekend = pd.DataFrame([
        row("SEED", snapshot="2026-10-30", close=103),
        row("SAME", snapshot="2026-10-30", close=102,
            valid=False, status="UNCONFIRMED"),
        row("OUT", snapshot="2026-10-30", close=102),
    ])
    current = pd.DataFrame([
        row("SEED", snapshot="2026-11-03", close=97,
            signal=False, status="BELOW_TRIGGER"),
        row("SAME", snapshot="2026-11-03", close=102,
            valid=True, status="ACTIONABLE"),
        row("NEW", snapshot="2026-11-03", trigger=120, close=123),
    ])
    # Monday and Tuesday had the same zone: an incremental K-line comparison
    # would say "unchanged", but the first *published* snapshot differs from Friday.
    daily = {"SEED": pd.DataFrame(
        {"Close": [97, 97]},
        index=pd.to_datetime(["2026-11-02", "2026-11-03"]),
    )}
    raw = build_observation_view(
        weekend, current, current, daily=daily, as_of=date(2026, 11, 3),
    )
    assert not raw.set_index("code").loc["SEED", "review_a_event"]
    view = decorate_observation_view(
        raw, complete=weekend, current=current, previous=None,
        first_midweek_snapshot=True,
    ).set_index("code")

    assert view.loc["SEED", "review_a_event"] == "ZONE → BELOW"
    assert view.loc["SEED", "review_a_focus_basis"] == "WEEKEND"
    assert bool(view.loc["SEED", "review_has_value_change"])
    assert view.loc["SAME", "review_a_event"] == "UNCONFIRMED → ACTIONABLE"
    assert view.loc["SAME", "ibd_entry_status"] == "ACTIONABLE"
    assert bool(view.loc["SAME", "review_a_has_value_change"])
    assert view.loc["NEW", "review_b_display_event"] == "NEW BP"
    assert view.loc["NEW", "review_b_display_basis"] == "WEEKEND"
    assert bool(view.loc["NEW", "review_b_has_value_change"])
    assert view.loc["OUT", "review_membership_event"] == "IN → OUT"
    assert bool(view.loc["OUT", "review_has_value_change"])


def test_unknown_publication_history_does_not_invent_first_midweek_events():
    from dashboard.services.bf_review_presentation import decorate_observation_view

    weekend = pd.DataFrame([row("SEED", snapshot="2026-10-30", close=102)])
    current = pd.DataFrame([
        row("SEED", snapshot="2026-11-03", close=98, signal=False),
        row("NEW", snapshot="2026-11-03", trigger=120, close=122),
    ])
    daily = {"SEED": pd.DataFrame(
        {"Close": [108, 98]}, index=pd.to_datetime(["2026-11-02", "2026-11-03"]),
    )}
    raw = build_observation_view(
        weekend, current, current, daily=daily, as_of=date(2026, 11, 3),
    )
    unverified = decorate_observation_view(
        raw, complete=weekend, current=current, previous=None,
        first_midweek_snapshot=False,
    ).set_index("code")
    assert unverified.loc["SEED", "review_a_event"] == "EXT → BELOW"
    assert not bool(unverified.loc["SEED", "review_a_has_value_change"])
    assert unverified.loc["NEW", "review_b_display_event"] == "SNAPSHOT"
    assert not bool(unverified.loc["NEW", "review_b_has_value_change"])

    # An explicitly verified first publication must use only the Friday-vs-
    # Tuesday snapshot difference, not the Monday-to-Tuesday daily transition.
    verified = decorate_observation_view(
        raw, complete=weekend, current=current, previous=None,
        first_midweek_snapshot=True,
    ).set_index("code")
    assert verified.loc["SEED", "review_a_event"] == "ZONE → BELOW"
    assert bool(verified.loc["SEED", "review_a_has_value_change"])
    assert verified.loc["NEW", "review_b_display_event"] == "NEW BP"


def test_later_midweek_snapshot_uses_last_published_midweek_across_skipped_days():
    from dashboard.services.bf_review_presentation import decorate_observation_view

    weekend = pd.DataFrame([row("A", snapshot="2026-10-30", close=102)])
    previous = pd.DataFrame([
        row("A", snapshot="2026-11-02", close=103),
        row("B", snapshot="2026-11-02", trigger=120, close=123),
    ])
    current = pd.DataFrame([
        row("A", snapshot="2026-11-05", close=98, status="BELOW_TRIGGER"),
        row("B", snapshot="2026-11-05", trigger=120, close=123),
        row("C", snapshot="2026-11-05", trigger=130, close=132),
    ])
    raw = build_observation_view(
        weekend, current, current, previous=previous, daily={},
        as_of=date(2026, 11, 5),
    )
    view = decorate_observation_view(
        raw, complete=weekend, current=current, previous=previous,
        first_midweek_snapshot=False,
    ).set_index("code")
    assert view.loc["A", "review_a_event"] == "ZONE → BELOW"
    assert view.loc["A", "review_a_focus_basis"] == "PREVIOUS_SNAPSHOT"
    assert view.loc["B", "review_b_display_event"] == "CURRENT"
    assert not bool(view.loc["B", "review_b_has_value_change"])
    assert view.loc["C", "review_b_display_event"] == "NEW BP"
    assert view.loc["C", "review_b_display_basis"] == "PREVIOUS_SNAPSHOT"


def test_first_midweek_flag_requires_correct_complete_week():
    from dashboard.services.bf_review_presentation import decorate_observation_view
    weekend = pd.DataFrame([row("OTHER", snapshot="2026-10-16")])
    current = pd.DataFrame([row("NEW", snapshot="2026-11-03", trigger=130, close=132)])
    raw = build_observation_view(
        weekend, current, current, as_of=date(2026, 11, 3), daily={},
    )
    view = decorate_observation_view(
        raw, complete=weekend, current=current, previous=None,
        first_midweek_snapshot=True,
    ).set_index("code")
    assert view.loc["NEW", "review_b_display_event"] == "SNAPSHOT"
    assert not bool(view.loc["NEW", "review_has_value_change"])


def test_previous_midweek_reports_verified_absence_separately_from_unreadable_history(tmp_path):
    import subprocess
    from dashboard.services.bf_observation import load_previous_midweek

    assert load_previous_midweek(tmp_path, date(2026, 11, 3), with_history_status=True) == (None, False)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "ci@example.invalid"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "CI"], cwd=tmp_path, check=True)
    pool = tmp_path / "us" / "breakout_follow_pool_midweek.csv"
    pool.parent.mkdir()
    pd.DataFrame([published_row("FIRST", snapshot="2026-11-03")]).to_csv(pool, index=False)
    subprocess.run(["git", "add", "us/breakout_follow_pool_midweek.csv"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-qm", "first valid publication"], cwd=tmp_path, check=True)
    frame, verified = load_previous_midweek(tmp_path, date(2026, 11, 3), with_history_status=True)
    assert frame is None and verified
    # Re-publishing the same market date must not create another Review baseline.
    pd.DataFrame([published_row("REVISED", snapshot="2026-11-03", trigger=101)]).to_csv(pool, index=False)
    subprocess.run(["git", "add", "us/breakout_follow_pool_midweek.csv"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-qm", "same-day revision"], cwd=tmp_path, check=True)
    frame, verified = load_previous_midweek(tmp_path, date(2026, 11, 3), with_history_status=True)
    assert verified and frame is None, "No earlier distinct in-week trading date"
    pd.DataFrame([published_row("NEXT", snapshot="2026-11-05")]).to_csv(pool, index=False)
    subprocess.run(["git", "add", "us/breakout_follow_pool_midweek.csv"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-qm", "later valid publication"], cwd=tmp_path, check=True)
    frame, verified = load_previous_midweek(tmp_path, date(2026, 11, 5), with_history_status=True)
    assert verified and frame is not None
    assert frame.iloc[0]["snapshot_date"] == "2026-11-03"
    pool.write_text("code,signal,latest_close\nBROKEN,True,102\n", encoding="utf-8")
    subprocess.run(["git", "add", "us/breakout_follow_pool_midweek.csv"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-qm", "corrupt latest prior"], cwd=tmp_path, check=True)
    frame, verified = load_previous_midweek(tmp_path, date(2026, 11, 6), with_history_status=True)
    assert frame is None and not verified



def test_same_market_date_publication_uses_earlier_trading_day_not_same_date():
    """Duplicate publications are corrections, not a daily review increment."""
    from dashboard.services.bf_review_presentation import decorate_observation_view

    weekend = pd.DataFrame([row("A", snapshot="2026-10-30", trigger=100, close=102)])
    earlier = pd.DataFrame([
        row("A", snapshot="2026-11-02", trigger=100, close=103),
        row("B", snapshot="2026-11-02", trigger=120, close=123,
            status="UNCONFIRMED", valid=False),
    ])
    # Another earlier version of the current market day may exist in Git;
    # it is intentionally not passed as previous_pool.
    current = pd.DataFrame([
        row("A", snapshot="2026-11-03", trigger=100, close=108,
            status="EXTENDED"),
        row("B", snapshot="2026-11-03", trigger=120, close=124,
            status="ACTIONABLE", valid=True),
        row("C", snapshot="2026-11-03", trigger=130, close=132),
    ])
    raw = build_observation_view(
        weekend, current, current, previous=earlier, daily={},
        as_of=date(2026, 11, 3),
    )
    view = decorate_observation_view(
        raw, complete=weekend, current=current, previous=earlier,
    ).set_index("code")
    assert view.loc["A", "review_a_event"] == "ZONE → EXT"
    assert view.loc["A", "review_a_focus_basis"] == "PREVIOUS_SNAPSHOT"
    assert bool(view.loc["A", "review_has_value_change"])
    assert view.loc["B", "review_b_display_event"] == "UNCONFIRMED → ACTIONABLE"
    assert bool(view.loc["B", "review_b_has_value_change"])
    assert view.loc["C", "review_b_display_event"] == "NEW BP"

def test_same_market_date_prior_is_not_a_valid_increment_boundary():
    from dashboard.services.bf_review_presentation import decorate_observation_view

    weekend = pd.DataFrame([row("A", snapshot="2026-10-30", close=102)])
    same_date = pd.DataFrame([row("A", snapshot="2026-11-03", close=98)])
    current = pd.DataFrame([row("A", snapshot="2026-11-03", close=108)])
    raw = build_observation_view(
        weekend, current, current, previous=same_date, daily={},
        as_of=date(2026, 11, 3),
    )
    view = decorate_observation_view(
        raw, complete=weekend, current=current, previous=same_date,
    ).set_index("code").loc["A"]
    assert not bool(view["review_has_value_change"])


def test_history_selects_latest_market_date_not_most_recent_git_commit(tmp_path):
    import subprocess
    from dashboard.services.bf_observation import load_previous_midweek

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "ci@example.invalid"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "CI"], cwd=tmp_path, check=True)
    pool = tmp_path / "us" / "breakout_follow_pool_midweek.csv"
    pool.parent.mkdir()
    commits = [
        ("2026-11-02", 99), ("2026-11-03", 102),
        ("2026-11-02", 98), ("2026-11-04", 102),
    ]
    for market_date, close in commits:
        pd.DataFrame([published_row("A", snapshot=market_date, close=close)]).to_csv(pool, index=False)
        subprocess.run(["git", "add", "us/breakout_follow_pool_midweek.csv"], cwd=tmp_path, check=True)
        subprocess.run(["git", "commit", "-qm", f"published {market_date} {close}"], cwd=tmp_path, check=True)

    previous, verified = load_previous_midweek(
        tmp_path, date(2026, 11, 4), with_history_status=True,
    )
    assert verified and previous is not None
    assert previous.iloc[0]["snapshot_date"] == "2026-11-03"
    assert previous.iloc[0]["latest_close"] == 102


def test_semantically_invalid_history_cannot_forge_confirmation_change(tmp_path):
    import subprocess
    from dashboard.services.bf_observation import load_previous_midweek

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "ci@example.invalid"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "CI"], cwd=tmp_path, check=True)
    pool = tmp_path / "us" / "breakout_follow_pool_midweek.csv"
    pool.parent.mkdir()
    for market_date in ["2026-11-02", "2026-11-03", "2026-11-04"]:
        record = published_row("A", snapshot=market_date, close=102)
        if market_date == "2026-11-03":
            record["ibd_entry_status"] = "UNCONFIRMED"  # contradicts valid=True
        pd.DataFrame([record]).to_csv(pool, index=False)
        subprocess.run(["git", "add", "us/breakout_follow_pool_midweek.csv"], cwd=tmp_path, check=True)
        subprocess.run(["git", "commit", "-qm", f"published {market_date}"], cwd=tmp_path, check=True)

    previous, verified = load_previous_midweek(
        tmp_path, date(2026, 11, 4), with_history_status=True,
    )
    assert verified and previous is not None
    assert previous.iloc[0]["snapshot_date"] == "2026-11-02"
    assert previous.iloc[0]["ibd_entry_status"] == "ACTIONABLE"


def test_invalid_old_same_day_revision_does_not_block_earlier_day(tmp_path):
    import subprocess
    from dashboard.services.bf_observation import load_previous_midweek

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "ci@example.invalid"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "CI"], cwd=tmp_path, check=True)
    pool = tmp_path / "us" / "breakout_follow_pool_midweek.csv"
    pool.parent.mkdir()
    for market_date, price in [
        ("2026-11-02", 103), ("2026-11-04", None), ("2026-11-04", 98),
    ]:
        record = published_row("A", snapshot=market_date, close=price or 98)
        if price is None:
            record["ibd_candidate_price"] = None
        pd.DataFrame([record]).to_csv(pool, index=False)
        subprocess.run(["git", "add", "us/breakout_follow_pool_midweek.csv"], cwd=tmp_path, check=True)
        subprocess.run(["git", "commit", "-qm", f"published {market_date} {price}"], cwd=tmp_path, check=True)

    previous, verified = load_previous_midweek(
        tmp_path, date(2026, 11, 4), with_history_status=True,
    )
    assert verified and previous is not None
    assert previous.iloc[0]["snapshot_date"] == "2026-11-02"
    assert previous.iloc[0]["latest_close"] == 103



def test_selected_weekly_history_rejects_cross_generation(tmp_path):
    import subprocess
    from dashboard.services.bf_observation import load_previous_midweek
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)
    git("init", "-q")
    git("config", "user.email", "ci@example.invalid")
    git("config", "user.name", "CI")
    pool = tmp_path / "us/breakout_follow_pool_midweek.csv"
    pool.parent.mkdir()
    def commit(day, version):
        pd.DataFrame([published_row("A", snapshot=day, close=102)]).to_csv(pool, index=False)
        git("add", str(pool))
        git("commit", "-qm", f"{day}\n\nWatch-BF-Version: {version}")
    commit("2026-11-27", "0.0.2")
    commit("2026-11-30", "0.0.3")
    # Prior-week snapshot is not used despite the old generation.
    assert load_previous_midweek(tmp_path, date(2026, 11, 30), with_history_status=True) == (None, True)
    commit("2026-12-01", "0.0.2")
    commit("2026-12-02", "0.0.3")
    with pytest.raises(RuntimeError, match="different BF version"):
        load_previous_midweek(tmp_path, date(2026, 12, 2), with_history_status=True)
