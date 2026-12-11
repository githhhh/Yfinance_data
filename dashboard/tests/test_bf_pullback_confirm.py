from datetime import date
from pathlib import Path
from subprocess import CalledProcessError, check_output

import pandas as pd
import pytest

from dashboard.services import bf_pullback_confirm as pb

PEAK = date(2026, 11, 9)
ORIGIN = date(2026, 10, 5)
END = "2026-12-04"


def row(code="PANW", **change):
    return dict({
        "code": code, "sector": "Technology Services", "industry": "Packaged Software",
        "breakout_date": "2026-10-05", "pullback_peak_date": "2026-11-09",
        "pullback_count": 1, "pullback_peak_price": 110, "latest_close": 83,
    }, **change)


def test_peak_volume_and_high_not_counted_and_three_full_bars_required():
    bars = [(95, 99), (88, 98), (83, 96)]
    assert pb.pending_high(100, bars[:2]) is None
    assert pb.pending_high(100, bars) == 99


def test_prior_trigger_and_no_rearming_in_same_episode():
    bars = [(85, 91), (84, 90), (83, 89)]
    # Exact touch is not confirmation; a subsequent bar updates High only
    # after checking Close against the previously known trigger.
    assert pb.pending_high(100, bars + [(91, 95)]) == 95
    assert pb.pending_high(100, bars + [(92, 96)]) is None
    assert pb.pending_high(100, bars + [(92, 96), (80, 85), (82, 86)]) is None
    # Recovering the old peak but not crossing the prior High leaves no Pending.
    assert pb.pending_high(100, [(85, 102), (84, 98), (83, 89), (100, 103)]) is None


def test_archive_is_bound_to_snapshot_and_canonical_peak():
    tape = pd.DataFrame({"Close": [100, 95, 88, 83, 105], "High": [110, 99, 98, 96, 112]},
                        index=pd.date_range(PEAK, periods=5, freq="W-MON", tz="America/New_York"))
    archive = {"PANW": tape.to_dict("split")}
    assert pb.pending_from_complete([row()], archive, END) == {"PANW": pb.Pending(ORIGIN, PEAK, 99)}
    with pytest.raises(ValueError, match="published Close"):
        pb.pending_from_complete([row(latest_close=87)], archive, END)
    with pytest.raises(ValueError, match="peak High"):
        pb.pending_from_complete([row(pullback_peak_price=113)], archive, END)
    with pytest.raises(ValueError, match="unordered"):
        pb.pending_from_complete([row()], {"PANW": tape.drop(tape.index[2])}, END)


def test_project_frozen_threshold_tracks_membership_and_same_round_only():
    frozen = {c: pb.Pending(ORIGIN, PEAK, 99) for c in ("EQ", "OUT", "SWITCH", "A", "ANCHOR", "ROUND", "REBASE")}
    base = [row(c) for c in frozen]
    target = [row("EQ", latest_close=99), row("SWITCH", latest_close=101, industry="Other"),
              row("A", latest_close=100, signal=False, pullback_peak_date="2026-11-13"),
              row("ANCHOR", latest_close=100, breakout_date="2026-10-12"),
              row("ROUND", latest_close=100, pullback_peak_date="2026-11-16"),
              row("REBASE", latest_close=100, pullback_peak_price=55),
              row("NEW", latest_close=100, signal=True)]
    now = pb.project_confirms(frozen, base, target)
    assert now == {("Technology Services", "Packaged Software"): {"A"}}
    assert pb.project_confirms(frozen, base, [row("A", latest_close=98)]) == {}


def test_view_keeps_ones_removed_and_ticker_swaps_with_equal_total():
    key = ("Technology Services", "Packaged Software")
    status = pb._period({key: {"MGNI"}}, {key: {"MGNI", "U"}})
    assert status["groups"] == [{"sector": key[0], "industry": key[1], "count": 1,
                                 "previous_count": 2, "tickers": [
                                     {"code": "MGNI", "change": ""},
                                     {"code": "U", "change": "removed"},
                                 ]}]
    assert pb._period({}, {key: {"U"}})["groups"][0]["count"] == 0
    assert pb._period({})["available"]
    assert not pb._period()["available"]
    swap = pb._period({key: {"NEW"}}, {key: {"OLD"}})["groups"][0]
    assert {r["change"] for r in swap["tickers"]} == {"added", "removed"}
    assert swap["count"] == swap["previous_count"] == 1


def test_same_version_complete_uses_prior_published_episode(monkeypatch, tmp_path):
    previous = {"ref": "prior", "snapshot_date": "2026-11-27", "rows": [row()]}
    current = {"ref": "now", "snapshot_date": END, "rows": [row(latest_close=105)]}
    monkeypatch.setattr(pb, "_git", lambda *args: b"")
    monkeypatch.setattr(pb, "published_complete_pools", lambda *args, **kwargs: [current, previous])
    monkeypatch.setattr(pb, "archived_complete_pool_ref", lambda root, ref, day: ref)
    monkeypatch.setattr(pb, "archive_pkl_paths", lambda *args: ("daily", "weekly"))
    monkeypatch.setattr(pb.pd, "read_pickle", lambda *args: {})
    monkeypatch.setattr(pb, "pending_from_complete", lambda *args: {"PANW": pb.Pending(ORIGIN, PEAK, 99)})
    versions = {"prior": "0.0.2", "now": "0.0.3"}
    monkeypatch.setattr(pb, "pool_version", lambda root, path, ref: versions[ref])
    def build():
        return pb.build_pullback_confirm_payload(
            tmp_path, tmp_path / pb.COMPLETE, tmp_path / pb.MIDWEEK,
            {"complete_snapshot_date": END}, "WEEKEND")["complete"]
    assert not build()["available"]
    versions["prior"] = "0.0.3"
    assert build()["groups"][0]["tickers"] == [{"code": "PANW", "change": ""}]
    # An archive failure hides only this optional view, not the Dashboard.
    def missing_archive(*_):
        raise ValueError("archive")
    monkeypatch.setattr(pb, "archive_pkl_paths", missing_archive)
    assert not build()["available"]


def test_pinned_software_trial_matches_the_published_market_dates(tmp_path):
    root = Path(__file__).resolve().parents[2]
    refs = ("55813fa7341fcdafbd8d83dfdb45d79762748774", "070cad16", "2cf26cd0")
    def git(*args):
        return check_output(["git", "-C", str(root), *args], timeout=20)
    try:
        for ref in refs:
            git("cat-file", "-e", f"{ref}^{{commit}}")
    except CalledProcessError:
        pytest.skip("Historical fixture not fetched")
    from io import BytesIO
    def load(ref, path):
        return pd.read_csv(BytesIO(git("show", f"{ref}:{path}")), keep_default_na=False).to_dict("records")
    c = load(refs[0], pb.COMPLETE)
    _, path = pb.archive_pkl_paths(root, refs[0])
    frozen = pb.pending_from_complete(c, pd.read_pickle(BytesIO(git("show", f"{refs[0]}:{path}"))), END)
    names = {r["code"] for r in c if r["industry"] == "Packaged Software"}
    assert len(frozen.keys() & names) == 24
    before, now = [pb.project_confirms(frozen, c, load(ref, pb.MIDWEEK)) for ref in refs[1:]]
    key = ("Technology Services", "Packaged Software")
    assert before[key] == {"MGNI", "U"}
    assert now[key] == {"MGNI"}
