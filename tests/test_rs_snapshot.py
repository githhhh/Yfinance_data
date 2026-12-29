from datetime import date
import pickle

import pandas as pd
import pytest

import rs_snapshot


ANCHORS = [215.26, 123.98, 99.07, 90.41, 79.74, 52.93, 18.46]


def series(values):
    return pd.Series(values, index=pd.bdate_range("2025-01-02", periods=len(values)))


def test_parse_rsrating_csv():
    lines = []
    d = pd.Timestamp("2026-08-20")
    for i, value in enumerate(ANCHORS):
        for j in range(5):
            day = d + pd.Timedelta(days=i * 5 + j)
            lines.append(f"{day.strftime('%Y%m%d')}T,0,1000,0,{value},0")
    anchors, source_date = rs_snapshot.parse_rsrating_csv("\n".join(lines))
    assert anchors == ANCHORS
    assert source_date == date(2026, 9, 23)


def test_raw_rs_matches_pine_formula():
    benchmark = series([100 + i * 0.1 for i in range(300)])
    stock = series([50 + i * 0.2 for i in range(300)])
    score = rs_snapshot.raw_rs(stock, benchmark)
    sp = stock.to_numpy()
    bp = benchmark.to_numpy()
    stock_perf = [sp[-1] / sp[-1 - n] for n in rs_snapshot.LOOKBACKS]
    bench_perf = [bp[-1] / bp[-1 - n] for n in rs_snapshot.LOOKBACKS]
    expected = (
        sum(w * p for w, p in zip(rs_snapshot.WEIGHTS, stock_perf))
        / sum(w * p for w, p in zip(rs_snapshot.WEIGHTS, bench_perf))
        * 100
    )
    assert score == pytest.approx(expected)


def test_raw_rs_uses_short_history_bar_index():
    benchmark = series([100 + i for i in range(300)])
    stock = pd.Series([10, 11, 12, 13, 14], index=benchmark.index[-5:])
    assert rs_snapshot.raw_rs(stock, benchmark) == pytest.approx((14 / 10) / (399 / 395) * 100)


def test_raw_rs_aligns_benchmark_to_stock_bars_with_missing_session():
    benchmark = series([100, 110, 120, 130, 140, 150])
    stock = pd.Series([10, 11, 13, 14, 15], index=benchmark.index[[0, 1, 3, 4, 5]])
    assert rs_snapshot.raw_rs(stock, benchmark) == pytest.approx(100)


def test_anchor_age_counts_us_trading_sessions():
    sessions = [
        date(2026, 9, 18),
        date(2026, 9, 21),
        date(2026, 9, 22),
        date(2026, 9, 23),
        date(2026, 9, 24),
    ]
    assert rs_snapshot.anchor_age(date(2026, 9, 18), sessions) == 4
    assert rs_snapshot.anchor_age(date(2026, 9, 23), sessions) == 1


def test_calendar_anchor_normalizes_to_reference_session():
    sessions = [date(2026, 9, 4), date(2026, 9, 8)]
    assert rs_snapshot.normalize_anchor_date(date(2026, 9, 7), sessions) == date(2026, 9, 4)


def test_compute_rows_rejects_age_five():
    idx = pd.bdate_range("2026-09-14", periods=6)
    data = {
        "^GSPC": pd.DataFrame({"Close": range(100, 106)}, index=idx),
        "FORM": pd.DataFrame({"Close": range(50, 56)}, index=idx),
    }
    with pytest.raises(rs_snapshot.StaleAnchorError):
        rs_snapshot.compute_rows(data, ANCHORS, idx[0].date())


def test_write_snapshot_replaces_old_only_after_new_exists(tmp_path):
    old = tmp_path / "rs_data_230926.csv"
    old.write_text("Ticker,RS,AnchorDate\nOLD,1,2026-09-22\n", encoding="utf-8")
    target = rs_snapshot.write_snapshot(
        [{"Ticker": "FORM", "RS": 88, "AnchorDate": "2026-09-23"}],
        date(2026, 9, 24),
        tmp_path,
    )
    assert target.name == "rs_data_240926.csv"
    assert target.exists()
    assert not old.exists()
    assert target.read_text(encoding="utf-8").splitlines()[0] == "Ticker,RS,AnchorDate"


def test_remote_failure_uses_cache_and_marks_check_day(monkeypatch, tmp_path):
    monkeypatch.setattr(rs_snapshot, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(rs_snapshot, "CACHE_PATH", tmp_path / "cache.json")
    rs_snapshot.write_cache(
        {
            "last_check_date": "2026-09-23",
            "source_date": "2026-09-23",
            "anchors": ANCHORS,
        }
    )

    def fail(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(rs_snapshot.urllib.request, "urlopen", fail)
    anchors, source_date, source = rs_snapshot.get_rsrating_anchors(date(2026, 9, 24))
    assert anchors == ANCHORS
    assert source_date == date(2026, 9, 23)
    assert source == "cache-fallback"
    assert rs_snapshot.read_cache()["last_check_date"] == "2026-09-24"


def test_same_day_cache_skips_remote(monkeypatch, tmp_path):
    monkeypatch.setattr(rs_snapshot, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(rs_snapshot, "CACHE_PATH", tmp_path / "cache.json")
    rs_snapshot.write_cache(
        {
            "last_check_date": "2026-09-24",
            "source_date": "2026-09-23",
            "anchors": ANCHORS,
        }
    )

    def unexpected(*args, **kwargs):
        raise AssertionError("remote should not be called")

    monkeypatch.setattr(rs_snapshot.urllib.request, "urlopen", unexpected)
    _, _, source = rs_snapshot.get_rsrating_anchors(date(2026, 9, 24))
    assert source == "cache"


def test_cleanup_stale_published_snapshots_when_refresh_is_unavailable(tmp_path):
    sessions = [
        date(2026, 9, 18),
        date(2026, 9, 21),
        date(2026, 9, 22),
        date(2026, 9, 23),
        date(2026, 9, 24),
        date(2026, 9, 25),
    ]
    stale = tmp_path / "rs_data_180926.csv"
    fresh = tmp_path / "rs_data_240926.csv"
    stale.write_text(
        "Ticker,RS,AnchorDate\nFORM,88,2026-09-18\n", encoding="utf-8"
    )
    fresh.write_text(
        "Ticker,RS,AnchorDate\nNET,90,2026-09-24\n", encoding="utf-8"
    )

    removed = rs_snapshot.cleanup_stale_published_snapshots(sessions, tmp_path)

    assert removed == [stale]
    assert not stale.exists()
    assert fresh.exists()


def test_rs_rating_matches_pine_band_edges():
    assert rs_snapshot.rs_rating(ANCHORS[0], ANCHORS) == 99
    assert rs_snapshot.rs_rating(ANCHORS[-1], ANCHORS) == 1
    assert 90 <= rs_snapshot.rs_rating(ANCHORS[1], ANCHORS) <= 98


def test_snapshot_output_has_only_required_columns(tmp_path):
    target = rs_snapshot.write_snapshot(
        [
            {"Ticker": "P", "RS": 77, "AnchorDate": "2026-09-23"},
            {"Ticker": "A", "RS": 99, "AnchorDate": "2026-09-23"},
            {"Ticker": "B", "RS": 77, "AnchorDate": "2026-09-23"},
        ],
        date(2026, 9, 24),
        tmp_path,
    )
    frame = pd.read_csv(target)
    assert frame.columns.tolist() == ["Ticker", "RS", "AnchorDate"]
    assert frame["Ticker"].tolist() == ["A", "P", "B"]
    assert b"\r\n" not in target.read_bytes()


def test_manual_pkl_entry_publishes_from_selected_existing_daily_file(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    results_dir = tmp_path / "results_pkl"
    results_dir.mkdir()
    idx = pd.bdate_range(end="2026-09-23", periods=6)
    data = {
        "^GSPC": pd.DataFrame({"Close": range(100, 106)}, index=idx),
        "FORM": pd.DataFrame({"Close": range(50, 56)}, index=idx),
    }
    pkl_path = results_dir / "stock_data_240926_1d.pkl"
    with pkl_path.open("wb") as fh:
        pickle.dump(data, fh)
    monkeypatch.setattr(
        rs_snapshot,
        "get_rsrating_anchors",
        lambda: (ANCHORS, date(2026, 9, 23), "remote"),
    )

    target = rs_snapshot.run(pkl_path=pkl_path)

    assert target.parent == rs_snapshot.RESULTS_DIR
    frame = pd.read_csv(target)
    assert frame["Ticker"].tolist() == ["FORM"]
    assert frame["AnchorDate"].tolist() == ["2026-09-23"]


def test_parse_rsrating_rejects_incomplete_transport_window():
    lines = []
    d = pd.Timestamp("2026-08-20")
    for i, value in enumerate(ANCHORS):
        for j in range(5):
            day = d + pd.Timedelta(days=i * 5 + j)
            lines.append(f"{day.strftime('%Y%m%d')}T,0,1000,0,{value},0")

    with pytest.raises(rs_snapshot.RSSnapshotError, match="Expected 35 RSRATING rows"):
        rs_snapshot.parse_rsrating_csv("\n".join(lines[:-1]))


def test_diagnostic_stale_anchor_does_not_delete_published_snapshot(monkeypatch, tmp_path):
    idx = pd.bdate_range("2026-09-18", periods=6)
    data = {
        "^GSPC": pd.DataFrame({"Close": range(100, 106)}, index=idx),
        "FORM": pd.DataFrame({"Close": range(50, 56)}, index=idx),
    }
    published = tmp_path / "rs_data_230926.csv"
    published.write_text(
        "Ticker,RS,AnchorDate\nFORM,88,2026-09-18\n", encoding="utf-8"
    )

    monkeypatch.setattr(rs_snapshot, "RESULTS_DIR", tmp_path)
    fake_pkl = tmp_path / "stock_data_240926_1d.pkl"
    fake_pkl.touch()
    monkeypatch.setattr(rs_snapshot, "find_latest_daily_pkl", lambda: fake_pkl)
    monkeypatch.setattr(rs_snapshot, "load_daily_pkl", lambda _: data)
    monkeypatch.setattr(
        rs_snapshot,
        "get_rsrating_anchors",
        lambda: (ANCHORS, date(2026, 9, 18), "cache"),
    )

    with pytest.raises(rs_snapshot.StaleAnchorError):
        rs_snapshot.run(["FORM"])

    assert published.exists()


def test_autonomous_source_pins_manifest_and_anchors_to_one_commit(monkeypatch):
    import json
    sha = "a" * 40
    calls = []
    lines = []
    for i, value in enumerate(ANCHORS):
        for j in range(5):
            day = pd.Timestamp("2026-08-20") + pd.Timedelta(days=i * 5 + j)
            lines.append(f"{day.strftime('%Y%m%d')}T,0,1000,0,{value},0")

    def remote(url):
        calls.append(url)
        if url == rs_snapshot.RS_COMMIT_URL:
            return json.dumps([{"sha": sha}])
        if url.endswith("/rs_meta.json"):
            return json.dumps({"schema_version": 1, "market_session": "2026-09-23"})
        return "\n".join(lines)

    monkeypatch.setattr(rs_snapshot, "read_remote_text", remote)
    assert rs_snapshot.fetch_rsrating_anchors() == (ANCHORS, date(2026, 9, 23))
    assert calls == [
        rs_snapshot.RS_COMMIT_URL,
        f"{rs_snapshot.RS_RAW_BASE}/{sha}/output/rs_meta.json",
        f"{rs_snapshot.RS_RAW_BASE}/{sha}/output/RSRATING.csv",
    ]


def test_manifest_mismatch_fails_closed(monkeypatch):
    import json
    monkeypatch.setattr(rs_snapshot, "read_remote_text", lambda url:
        json.dumps([{"sha": "a" * 40}]) if url == rs_snapshot.RS_COMMIT_URL
        else json.dumps({"schema_version": 1, "market_session": "2026-09-24"})
        if url.endswith("rs_meta.json") else "ignored")
    monkeypatch.setattr(rs_snapshot, "parse_rsrating_csv", lambda _: (ANCHORS, date(2026, 9, 23)))
    with pytest.raises(rs_snapshot.RSSnapshotError, match="differs"):
        rs_snapshot.fetch_rsrating_anchors()


def test_failed_first_fetch_retries_same_day(monkeypatch, tmp_path):
    monkeypatch.setattr(rs_snapshot, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(rs_snapshot, "CACHE_PATH", tmp_path / "new-source-cache.json")
    today = date(2026, 9, 24)
    def fail():
        raise OSError("not published yet")
    monkeypatch.setattr(rs_snapshot, "fetch_rsrating_anchors", fail)
    with pytest.raises(rs_snapshot.RSSnapshotError):
        rs_snapshot.get_rsrating_anchors(today)
    monkeypatch.setattr(rs_snapshot, "fetch_rsrating_anchors", lambda: (ANCHORS, today))
    assert rs_snapshot.get_rsrating_anchors(today) == (ANCHORS, today, "remote")


def test_publication_rejects_anchor_newer_than_local_history(monkeypatch, tmp_path):
    idx = pd.bdate_range("2026-09-18", periods=5)
    data = {"^GSPC": pd.DataFrame({"Close": range(100, 105)}, index=idx)}
    pkl = tmp_path / "stock_data_240926_1d.pkl"
    with pkl.open("wb") as fh:
        pickle.dump(data, fh)
    monkeypatch.setattr(rs_snapshot, "get_rsrating_anchors",
                        lambda: (ANCHORS, date(2026, 9, 25), "remote"))
    monkeypatch.setattr(rs_snapshot, "RESULTS_DIR", tmp_path)
    with pytest.raises(rs_snapshot.RSSnapshotError, match="absent from benchmark"):
        rs_snapshot.run(["^GSPC"], pkl_path=pkl)


def test_rate_limit_uses_git_head_and_validates_ref(monkeypatch):
    from urllib.error import HTTPError
    import subprocess

    def denied(url):
        raise HTTPError(url, 403, "rate limit exceeded", {"X-RateLimit-Remaining": "0"}, None)

    monkeypatch.setattr(rs_snapshot, "read_remote_text", denied)
    sha = "d" * 40

    def git(command, **kwargs):
        assert command == ["git", "ls-remote", "https://github.com/githhhh/rs-log.git", "HEAD"]
        assert 0 < kwargs["timeout"] <= 30
        return sha + "\tHEAD\n"

    monkeypatch.setattr(subprocess, "check_output", git)
    assert rs_snapshot.resolve_rs_commit() == sha
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "bad\tHEAD\n")
    with pytest.raises(rs_snapshot.RSSnapshotError):
        rs_snapshot.resolve_rs_commit()


def test_auth_only_on_rs_api_without_redirect_forwarding(monkeypatch):
    from io import BytesIO
    from urllib import request

    monkeypatch.setenv("GITHUB_TOKEN", "fixture")
    requests = []

    def open_url(req, timeout):
        requests.append(req)
        return BytesIO(b"ok")

    monkeypatch.setattr(request, "urlopen", open_url)
    for url in [rs_snapshot.RS_COMMIT_URL, rs_snapshot.RS_RAW_BASE + "/file",
                "https://api.github.com.example.org/repos/githhhh/rs-log/commits"]:
        rs_snapshot.read_remote_text(url)
    assert requests[0].get_header("Authorization") == "Bearer fixture"
    assert "Authorization" not in requests[0].headers
    assert all(not r.has_header("Authorization") for r in requests[1:])


def test_raw_outage_uses_same_commit_on_contents_api(monkeypatch):
    sha = "e" * 40
    urls = []

    def read(url):
        urls.append(url)
        if len(urls) == 1:
            raise OSError("unavailable")
        return '{"encoding":"base64","content":"b2s="}'

    monkeypatch.setattr(rs_snapshot, "read_remote_text", read)
    assert rs_snapshot.read_rs_file(sha, "rs_stocks.csv") == "ok"
    assert urls == [
        f"{rs_snapshot.RS_RAW_BASE}/{sha}/output/rs_stocks.csv",
        f"{rs_snapshot.RS_API}contents/output/rs_stocks.csv?ref={sha}",
    ]
