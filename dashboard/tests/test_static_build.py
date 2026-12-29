from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from dashboard.build_static import (
    PUBLIC_DASHBOARD_ROW_FIELDS,
    _records,
    _with_ga4_tag,
    build_dashboard_payload,
    build_site,
)
from dashboard.data_utils import load_pool_csv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"
COMPLETE = PROJECT_ROOT / "us" / "breakout_follow_pool.csv"
MIDWEEK = PROJECT_ROOT / "us" / "breakout_follow_pool_midweek.csv"


def test_static_payload_uses_authoritative_normalized_complete_pool() -> None:
    payload = build_dashboard_payload(
        complete_path=COMPLETE,
        midweek_path=MIDWEEK,
        window_date=date(2026, 9, 5),
    )
    normalized = load_pool_csv(COMPLETE)

    assert payload["schema_version"] == 3
    assert len(payload["views"]["weekend"]["rows"]) == len(normalized)
    assert payload["meta"]["complete_snapshot_date"] is not None
    assert payload["default_period"] in {"WEEKEND", "MIDWEEK"}
    assert set(payload["views"]) == {"weekend", "midweek"}
    assert "rs_reference" not in payload["meta"]

    row = payload["views"]["weekend"]["rows"][0]
    assert set(row).issubset(PUBLIC_DASHBOARD_ROW_FIELDS)
    for field in (
        "code",
        "signal",
        "ibd_entry_status",
        "ibd_breakout_quality",
        "review_watch_active",
        "review_effective_entry_status",
        "review_priority",
        "buy_point_date",
        "ceiling",
        "ceiling_date",
        "breakout_date",
    ):
        assert field in row

    midweek_rows = payload["views"]["midweek"]["rows"]
    if payload["meta"]["midweek_baseline_available"] and midweek_rows:
        midweek_row = midweek_rows[0]
        for field in (
            "review_has_value_change",
            "review_buy_point_change_label",
            "review_weekend_buy_point_change",
            "review_new_buy_point",
            "review_new_buy_point_zone",
            "review_buy_point_priority",
        ):
            assert field in midweek_row

    payload_text = json.dumps(payload)
    for field in (
        "rank_C_continuous",
        "C_continuous",
        "rs_percentile",
        "rs_1m_percentile",
        "rs_3m_percentile",
        "rs_6m_percentile",
        "ibd_candidate_extra",
    ):
        assert field not in payload_text


def test_selected_price_reversion_survives_public_json_projection() -> None:
    from dashboard.services.bf_observation import build_observation_view
    from dashboard.services.bf_review_presentation import decorate_observation_view

    def signal(price: float, day: str) -> dict:
        return {
            "code": "RETURNED", "snapshot_date": day, "signal": True,
            "ibd_candidate_rule": "pivot", "ibd_candidate_price": price,
            "ibd_candidate_extra": "{}", "ibd_entry_valid": True,
            "ibd_entry_status": "ACTIONABLE", "latest_close": 102.0,
        }

    complete = pd.DataFrame([signal(100.0, "2026-10-16")])
    previous = pd.DataFrame([signal(103.0, "2026-10-19")])
    current = pd.DataFrame([signal(100.0, "2026-10-20")])
    raw = build_observation_view(
        complete, current, current, previous=previous, daily={},
        as_of=date(2026, 10, 20),
    )
    decorated = decorate_observation_view(
        raw, complete=complete, current=current, previous=previous,
    )
    assert not decorated.iloc[0]["review_a_has_value_change"]
    assert not decorated.iloc[0]["review_b_active"]

    # The public whitelist must pass the selected-price event to the browser
    # while rejecting both old structural-verification business fields.
    injected = decorated.assign(
        review_b_verified=True, review_b_identity_state="EXACT",
    )
    exported = _records(injected)[0]
    assert exported["review_selected_price_event"] == "BP CHANGED"
    assert exported["review_has_value_change"] is True
    assert "review_b_verified" not in exported
    assert "review_b_identity_state" not in exported
    assert "review_b_verified" not in PUBLIC_DASHBOARD_ROW_FIELDS
    assert "review_b_identity_state" not in PUBLIC_DASHBOARD_ROW_FIELDS


def test_static_records_fail_closed_on_new_pool_columns() -> None:
    frame = pd.DataFrame(
        [
            {
                "code": "SAFE",
                "signal": True,
                "ibd_entry_status": "ACTIONABLE",
                "future_private_field": "must-not-publish",
            }
        ]
    )

    row = _records(frame)[0]

    assert row["code"] == "SAFE"
    assert "future_private_field" not in row
    assert set(row).issubset(PUBLIC_DASHBOARD_ROW_FIELDS)


def test_static_records_publish_pullback_structure_anchor_only_when_authoritative() -> None:
    frame = pd.DataFrame(
        [
            {
                "code": "STRUCT",
                "signal": True,
                "pullback_peak_date": "2026-06-22",
                "pullback_peak_price": 61.5,
                "pullback_duration_weeks": 4,
            }
        ]
    )

    row = _records(frame)[0]

    assert row["pullback_peak_date"] == "2026-06-22"
    assert row["pullback_peak_price"] == 61.5


def test_static_records_normalize_missing_pullback_peak_date() -> None:
    frame = pd.DataFrame(
        [
            {"code": "MISSING", "pullback_peak_date": "NaT"},
            {"code": "REAL", "pullback_peak_date": pd.Timestamp("2026-06-22")},
        ]
    )

    rows = _records(frame)

    assert rows[0]["pullback_peak_date"] is None
    assert rows[1]["pullback_peak_date"] == "2026-06-22"


def test_breakout_date_is_public_and_distinct_from_buy_point_date() -> None:
    frame = pd.DataFrame([{
        "code": "BASE",
        "ibd_candidate_rule": "ceiling",
        "ibd_candidate_price": 14.99,
        "ceiling": 14.99,
        "ceiling_date": pd.Timestamp("2026-02-09"),
        "breakout_date": pd.Timestamp("2026-06-08"),
    }])

    row = _records(frame)[0]
    assert row["ceiling_date"] == "2026-02-09"
    assert row["breakout_date"] == "2026-06-08"
    assert row["buy_point_date"] == "2026-02-09"


def test_buy_point_provenance_is_setup_aware_and_private_extra_stays_private() -> None:
    frame = pd.DataFrame(
        [
            {
                "code": "CEIL",
                "signal": True,
                "ibd_candidate_rule": "ceiling",
                "ibd_candidate_price": 63.52,
                "ceiling": 63.52,
                "ceiling_date": "2025-10-06",
                "ibd_candidate_extra": "{}",
            },
            {
                "code": "STALE_CEIL",
                "signal": True,
                "ibd_candidate_rule": "ceiling",
                "ibd_candidate_price": 63.52,
                "ceiling": 70.00,
                "ceiling_date": "2026-09-07",
                "ibd_candidate_extra": "{}",
            },
            {
                "code": "PIV",
                "signal": True,
                "ibd_candidate_rule": "pivot",
                "ibd_candidate_price": 93.37,
                "ceiling": 57.68,
                "ceiling_date": "2024-05-20",
                "ibd_candidate_extra": json.dumps(
                    {
                        "pivot_candidates": [
                            {"price": 90.0, "resistance_date": "2026-08-31"},
                            {"price": 93.37, "resistance_date": "2026-09-07"},
                        ],
                        "overridden_signal_source": "three_weeks_tight_breakout",
                    }
                ),
            },
            {
                "code": "PIV_SELECTED",
                "signal": True,
                "ibd_candidate_rule": "pivot",
                "ibd_candidate_price": 43.98,
                "ibd_candidate_extra": json.dumps(
                    {
                        "selected_pivot": {
                            "price": 43.98,
                            "resistance_date": "2026-09-08",
                        },
                        "pivot_candidates": [
                            {"price": 43.98, "resistance_date": "2026-09-08"},
                            {"price": 44.95, "resistance_date": "2026-09-01"},
                        ],
                    }
                ),
            },
            {
                "code": "MA10",
                "signal": True,
                "ibd_candidate_rule": "ma10_touch_confirm",
                "ibd_candidate_price": 38.9,
                "ibd_candidate_extra": json.dumps(
                    {
                        "pending_high": 38.9,
                        "touch_date": "2026-08-17",
                        "confirm_date": "2026-09-07",
                    }
                ),
            },
            {
                "code": "PB",
                "signal": True,
                "ibd_candidate_rule": "ceiling_pullback",
                "ibd_candidate_price": 48.21,
                "ceiling": 45.99,
                "ceiling_date": "2025-12-08",
                "ibd_candidate_extra": json.dumps(
                    {
                        "pending_high": 48.21,
                        "touch_high": 48.21,
                        "touch_date": "2026-08-17",
                        "confirm_date": "2026-09-07",
                    }
                ),
            },
            {
                "code": "3WT",
                "signal": True,
                "snapshot_date": "2026-09-11",
                "ibd_candidate_rule": "three_weeks_tight",
                "ibd_candidate_price": 68.38,
                "ibd_candidate_extra": json.dumps(
                    {
                        "twk_high": 68.38,
                        "status": "breakout",
                        "tight_weeks": 3,
                    }
                ),
            },
        ]
    )

    rows = {row["code"]: row for row in _records(frame)}

    assert rows["CEIL"]["buy_point_date"] == "2025-10-06"
    assert rows["STALE_CEIL"]["buy_point_date"] is None
    assert rows["PIV"]["buy_point_date"] == "2026-09-07"
    assert rows["PIV"]["ceiling"] == 57.68
    assert rows["PIV"]["ceiling_date"] == "2024-05-20"
    assert rows["PIV"]["overridden_signal_source"] == "three_weeks_tight_breakout"
    assert rows["CEIL"]["overridden_signal_source"] is None
    assert rows["PIV_SELECTED"]["buy_point_date"] == "2026-09-08"
    assert rows["MA10"]["buy_point_date"] is None
    assert rows["PB"]["buy_point_date"] == "2026-08-17"
    assert rows["3WT"]["buy_point_date"] is None
    assert all("ibd_candidate_extra" not in row for row in rows.values())


def test_static_site_build_is_self_contained(tmp_path: Path) -> None:
    output = build_site(
        tmp_path / "site",
        complete_path=COMPLETE,
        midweek_path=MIDWEEK,
        window_date=date(2026, 9, 5),
    )

    for path in (
        output / "index.html",
        output / "app.js",
        output / "dashboard_data.js",
        output / "navigation_runtime.js",
        output / "navigation.css",
        output / "secondary_table.js",
        output / "review_views.js",
        output / "watch_runtime.js",
        output / "watch.css",
        output / "pool-exit-watch.html",
        output / "table_enhancements.js",
        output / "rs_runtime.js",
        output / "styles.css",
        output / "manifest.webmanifest",
        output / ".nojekyll",
        output / "data" / "dashboard.json",
        output / "data" / "rs_snapshot.json",
    ):
        assert path.exists(), path

    dashboard_json = (output / "data" / "dashboard.json").read_text(encoding="utf-8")
    payload = json.loads(dashboard_json)
    assert payload["views"]["weekend"]["rows"]
    assert "rs_reference" not in payload["meta"]
    for field in (
        "rank_C_continuous",
        "C_continuous",
        "rs_percentile",
        "rs_1m_percentile",
        "rs_3m_percentile",
        "rs_6m_percentile",
        "ibd_candidate_extra",
    ):
        assert field not in dashboard_json
    for view in payload["views"].values():
        for row in view["rows"]:
            assert set(row).issubset(PUBLIC_DASHBOARD_ROW_FIELDS)

    index = (output / "index.html").read_text(encoding="utf-8")
    assert "streamlit" not in index.lower()
    assert "table_enhancements.js" in index
    assert "rs_runtime.js" in index
    assert "Dashboard mode" not in index

    app = (output / "app.js").read_text(encoding="utf-8")
    assert "Selected Overview" in app
    assert "RS Reference" in app
    assert "Buy Point Date" in app
    assert 'facts.base_depth_pct' in app
    assert 'facts.base_duration_weeks' in app
    assert 'facts.pullback_peak_date' in app
    assert 'facts.pullback_peak_price' in app
    assert 'facts.eps_yoy_growth' in app
    assert 'facts.dist_to_52w_high_pct' in app
    assert 'data-action="detail"' not in app
    assert "C Rank" not in app
    assert "rank_C_continuous" not in app
    assert "C_RANK" not in app

    runtime = (output / "rs_runtime.js").read_text(encoding="utf-8")
    assert "githhhh / rs-log" not in runtime
    assert "https://github.com/githhhh/rs-log" not in runtime
    assert "rs-source-link" not in runtime
    assert "rs-log" not in app
    for script in ("review_views.js", "pullback_runtime.js"):
        assert "rs-log" not in (output / script).read_text(encoding="utf-8")
    assert "./data/rs_snapshot.json" in runtime
    for script in output.glob("*.js"):
        source = script.read_text(encoding="utf-8")
        assert "api.github.com" not in source
        assert "raw.githubusercontent.com" not in source
    assert "Reference only; never used by Pool, Gate, Top3 or default ordering." in runtime
    assert "Older than Pool" in runtime
    assert "Newer than Pool" in runtime
    assert "Loading reference" in runtime
    assert "Public reference · not official IBD RS" in runtime
    assert 'data-rs-info' in runtime
    assert "↻ Refresh" in runtime
    assert "↻ Retry" in runtime
    assert 'removeAttribute("data-rs-enhanced")' in runtime
    assert "Not used in Review Priority" not in runtime
    assert "scheduled" not in runtime.lower()

    enhancements = (output / "table_enhancements.js").read_text(encoding="utf-8")
    assert "Breakout Price Quality" in enhancements
    assert "Powerful" in enhancements
    assert "C Rank" not in enhancements
    assert "data-c-rank-table" not in enhancements

    styles = (output / "styles.css").read_text(encoding="utf-8")
    assert ".reference-header" not in styles
    assert ".reference-rule" not in styles
    assert ".topn-select" not in styles


def test_streamlit_runtime_has_been_removed() -> None:
    for relative in (
        "app.py",
        "run_app.py",
        "table_view.py",
        "review_styles.py",
        "review_tooltip.py",
        ".streamlit/config.toml",
    ):
        assert not (DASHBOARD_DIR / relative).exists()

    requirements = (DASHBOARD_DIR / "requirements.txt").read_text(encoding="utf-8").lower()
    for dependency in ("streamlit", "plotly", "aggrid"):
        assert dependency not in requirements


def test_ga4_tag_is_opt_in_and_rejects_invalid_ids() -> None:
    source = (DASHBOARD_DIR / "index.html").read_text(encoding="utf-8")
    assert _with_ga4_tag(source, None) == source
    assert _with_ga4_tag(source, "") == source

    configured = _with_ga4_tag(source, "G-TEST1234")
    assert configured.count("https://www.googletagmanager.com/gtag/js?id=G-TEST1234") == 1
    assert configured.count("gtag('config', 'G-TEST1234')") == 1
    assert configured.index("Google tag (gtag.js)") < configured.index("<title>Breakout Pool</title>")

    for invalid in ("UA-12345", "G-abc123", 'G-TEST"><script>'):
        with pytest.raises(ValueError, match="GA4_MEASUREMENT_ID"):
            _with_ga4_tag(source, invalid)


def test_ga4_is_injected_only_into_built_site(tmp_path: Path) -> None:
    output = build_site(
        tmp_path / "site",
        complete_path=COMPLETE,
        midweek_path=MIDWEEK,
        window_date=date(2026, 9, 5),
        ga4_measurement_id="G-TEST1234",
    )
    generated = (output / "index.html").read_text(encoding="utf-8")
    original = (DASHBOARD_DIR / "index.html").read_text(encoding="utf-8")
    assert "gtag('config', 'G-TEST1234')" in generated
    assert "googletagmanager.com/gtag/js" not in original



def test_first_midweek_static_payload_uses_verified_weekend_snapshot(monkeypatch):
    """Actual committed pools must not produce an empty Review Now after skipped jobs."""
    from dashboard import build_static
    from bf_snapshot import is_valid_complete_baseline

    complete = pd.read_csv(COMPLETE, dtype={"code": str})
    current = pd.read_csv(MIDWEEK, dtype={"code": str})
    complete_day = pd.to_datetime(complete["snapshot_date"]).dt.date.unique()
    current_day = pd.to_datetime(current["snapshot_date"]).dt.date.unique()
    if (len(complete_day) != 1 or len(current_day) != 1
            or not is_valid_complete_baseline(complete_day[0], current_day[0])):
        pytest.skip("checked-in fixtures are not a comparable Weekend/Midweek pair")

    def verified_first(_root, _day, *, with_history_status=False):
        assert with_history_status
        return None, True

    monkeypatch.setattr(build_static, "load_previous_midweek", verified_first)
    payload = build_dashboard_payload(
        complete_path=COMPLETE, midweek_path=MIDWEEK,
        window_date=current_day[0], daily={},
    )
    assert payload["meta"]["review_comparison_basis"] == "WEEKEND"
    assert payload["meta"]["review_comparison_date"] == complete_day[0].isoformat()
    rows = {row["code"]: row for row in payload["views"]["midweek"]["rows"]}
    assert rows
    first_b = [r for r in rows.values() if r["review_b_active"]]
    assert all(r["review_b_display_event"] == "NEW BP" for r in first_b)
    assert all(r["review_b_has_value_change"] for r in first_b)
    assert any(r["review_has_value_change"] for r in rows.values()), (
        "First published Midweek must compare against the Weekend Pool"
    )

    # Broken/unavailable Git history is not proof of first publication.
    monkeypatch.setattr(
        build_static, "load_previous_midweek",
        lambda _root, _day, *, with_history_status=False: (None, False),
    )
    unavailable = build_dashboard_payload(
        complete_path=COMPLETE, midweek_path=MIDWEEK,
        window_date=current_day[0], daily={},
    )
    assert unavailable["meta"]["review_comparison_basis"] == "UNAVAILABLE"
    assert not any(
        row["review_has_value_change"] for row in unavailable["views"]["midweek"]["rows"]
    )


def test_static_payload_prefers_supplied_same_week_midweek_over_weekend(monkeypatch):
    from dashboard import build_static
    from bf_snapshot import is_valid_complete_baseline

    complete = pd.read_csv(COMPLETE, dtype={"code": str})
    current = pd.read_csv(MIDWEEK, dtype={"code": str})
    complete_date = pd.to_datetime(complete["snapshot_date"]).dt.date.unique()
    current_date = pd.to_datetime(current["snapshot_date"]).dt.date.unique()
    if (len(complete_date) != 1 or len(current_date) != 1
            or not is_valid_complete_baseline(complete_date[0], current_date[0])
            or current_date[0].weekday() == 0):
        pytest.skip("fixtures do not support a prior same-week session")

    # Inject a known previous published snapshot with identical prices.
    # No missing-day assumptions may force fallback to Weekend.
    previous = current.copy()
    previous_day = current_date[0] - pd.Timedelta(days=1)
    previous["snapshot_date"] = previous_day.isoformat()
    monkeypatch.setattr(
        build_static, "load_previous_midweek",
        lambda *_args, **_kwargs: pytest.fail("Must use supplied previous snapshot"),
    )
    payload = build_dashboard_payload(
        complete_path=COMPLETE, midweek_path=MIDWEEK,
        window_date=current_date[0], daily={},
        previous_pool=previous,
    )
    assert payload["meta"]["review_comparison_basis"] == "MIDWEEK"
    assert payload["meta"]["review_comparison_date"] == previous_day.isoformat()
    for item in payload["views"]["midweek"]["rows"]:
        if item["review_b_active"]:
            assert item["review_b_display_event"] == "CURRENT"
            assert not item["review_b_has_value_change"]


def test_unpublished_external_midweek_cannot_borrow_repository_git_history(tmp_path, monkeypatch):
    """--midweek external.csv must not create official Review Now events."""
    from dashboard import build_static
    from bf_snapshot import is_valid_complete_baseline

    complete = pd.read_csv(COMPLETE, dtype={"code": str})
    current = pd.read_csv(MIDWEEK, dtype={"code": str})
    complete_dates = pd.to_datetime(complete["snapshot_date"]).dt.date.unique()
    current_dates = pd.to_datetime(current["snapshot_date"]).dt.date.unique()
    if (len(complete_dates) != 1 or len(current_dates) != 1
            or not is_valid_complete_baseline(complete_dates[0], current_dates[0])):
        pytest.skip("checked-in snapshots are not a comparable Weekend/Midweek pair")

    active = current.loc[current["signal"].astype(str).str.lower().eq("true")]
    assert not active.empty
    extra = active.iloc[[0]].copy()
    extra["code"] = "UNPUBLISHED_AUDIT_TEST"
    custom = pd.concat([current, extra], ignore_index=True)
    external_path = tmp_path / "external.csv"
    custom.to_csv(external_path, index=False)

    def forbidden_history(*_args, **_kwargs):
        pytest.fail("External CSV must not use repository Git publication history")
    monkeypatch.setattr(build_static, "load_previous_midweek", forbidden_history)

    payload = build_dashboard_payload(
        complete_path=COMPLETE, midweek_path=external_path,
        window_date=current_dates[0], daily={},
    )
    assert payload["meta"]["review_comparison_basis"] == "UNAVAILABLE"
    assert payload["meta"]["review_comparison_date"] is None
    rows = {r["code"]: r for r in payload["views"]["midweek"]["rows"]}
    assert "UNPUBLISHED_AUDIT_TEST" in rows
    assert rows["UNPUBLISHED_AUDIT_TEST"]["review_b_display_event"] == "SNAPSHOT"
    assert not any(r["review_has_value_change"] for r in rows.values())



def test_unpublished_external_weekend_cannot_borrow_repository_git_history(tmp_path, monkeypatch):
    """The fixed Weekend comparator must also come from its published file."""
    from dashboard import build_static
    from bf_snapshot import is_valid_complete_baseline

    complete = pd.read_csv(COMPLETE, dtype={"code": str})
    current = pd.read_csv(MIDWEEK, dtype={"code": str})
    complete_dates = pd.to_datetime(complete["snapshot_date"]).dt.date.unique()
    current_dates = pd.to_datetime(current["snapshot_date"]).dt.date.unique()
    if (len(complete_dates) != 1 or len(current_dates) != 1
            or not is_valid_complete_baseline(complete_dates[0], current_dates[0])):
        pytest.skip("checked-in snapshots are not a comparable Weekend/Midweek pair")

    external_complete = tmp_path / "complete.csv"
    complete.to_csv(external_complete, index=False)

    def forbidden_history(*_args, **_kwargs):
        pytest.fail("External Weekend input must not reuse Git publication history")
    monkeypatch.setattr(build_static, "load_previous_midweek", forbidden_history)

    payload = build_dashboard_payload(
        complete_path=external_complete, midweek_path=MIDWEEK,
        window_date=current_dates[0], daily={},
    )
    assert payload["meta"]["review_comparison_basis"] == "UNAVAILABLE"
    assert payload["meta"]["review_comparison_date"] is None
    assert not any(r["review_has_value_change"] for r in payload["views"]["midweek"]["rows"])
