"""Focused adversarial tests for manual BF Watch download holds."""
from __future__ import annotations
import subprocess
from pathlib import Path

import pandas as pd
import pytest
import pool_exit_watch_store as store


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def official_repo(tmp_path: Path, *, ceiling=100.0, close=110.0) -> Path:
    root = tmp_path / "data"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    git(root, "config", "user.email", "hold@example.invalid")
    git(root, "config", "user.name", "Watch test")
    git(root, "branch", "-M", "main")
    (root / "us").mkdir()
    frame = pd.DataFrame([{"code": "A", "snapshot_date": "2026-10-30",
                           "ceiling": ceiling, "latest_close": close}])
    frame.to_csv(root / "us" / "breakout_follow_pool.csv", index=False)
    source, digest = store.pool_identity(frame)
    store.watch_frame([{"code": "A", "watch_cycle_id": "A:2026-10-26",
                        "phase": "OBSERVING", "events": [],
                        "original_ceiling": ceiling, "anchor_close": close}],
                      snapshot_date=source, pool_codes_hash=digest).to_csv(
                          root / store.WATCH_COMPLETE, index=False, encoding="utf-8-sig")
    git(root, "add", "us")
    git(root, "commit", "-qm", f"paired\n\nWatch-Source-Date: {source}\nWatch-Codes-SHA256: {digest}")
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)
    git(root, "remote", "add", "origin", str(remote))
    git(root, "push", "-u", "origin", "main")
    return root


def test_only_strict_24_columns_and_one_time_migration():
    assert len(store.COLUMNS) == 24
    frame = store.watch_frame([{"code": "A", "phase": "OBSERVING",
                                "watch_cycle_id": "A:2026-10-26"}],
                              snapshot_date="2026-10-30", pool_codes_hash="digest")
    assert list(frame.columns) == list(store.COLUMNS)
    with pytest.raises(ValueError, match="24-column"):
        store.parse_watch_frame(frame.assign(source_pool_date="2026-10-30"))


def test_active_same_cycle_inherits_manual_clear_and_ended_or_new_does_not():
    published = [
        {"code": "A", "phase": "OBSERVING", "watch_cycle_id": "A:old",
         "download_hold_reason": "REQUEST_ERROR"},
        {"code": "B", "phase": "AWAITING_DATA", "watch_cycle_id": "B:old",
         "download_hold_reason": ""},
    ]
    draft = store.watch_frame([
        {"code": "A", "phase": "OBSERVING", "watch_cycle_id": "A:old",
         "download_hold_reason": ""},
        {"code": "B", "phase": "OBSERVING", "watch_cycle_id": "B:old",
         "download_hold_reason": "STALE_HOLD"},
        {"code": "C", "phase": "OBSERVING", "watch_cycle_id": "C:new",
         "download_hold_reason": "STALE_HOLD"},
        {"code": "D", "phase": "RETURNED", "watch_cycle_id": "D:old",
         "download_hold_reason": "STALE_HOLD"},
        {"code": "E", "phase": "PROVISIONAL_OUT", "watch_cycle_id": "",
         "download_hold_reason": "STALE_HOLD"},
    ], snapshot_date="2026-10-30", pool_codes_hash="digest")
    merged = store.inherit_download_holds(draft, published)
    got = dict(zip(merged.code, merged.download_hold_reason))
    assert got == {"A": "REQUEST_ERROR", "B": "", "C": "", "D": "", "E": ""}
    store.parse_watch_frame(merged)


def test_hold_excludes_even_if_independently_selected_and_preserves_normal_list(tmp_path):
    from DataStore import apply_final_download_filter
    frame = store.watch_frame([
        {"code": "BRK.B", "phase": "OBSERVING",
         "watch_cycle_id": "BRK.B:2026-10-26", "download_hold_reason": "REQUEST_ERROR"},
        {"code": "A", "phase": "OBSERVING", "watch_cycle_id": "A:2026-10-26"},
    ], snapshot_date="2026-10-30", pool_codes_hash="digest")
    folder = tmp_path / "us"
    folder.mkdir()
    frame.to_csv(folder / "bf_pool_exit_watch.csv", index=False)
    assert store.held_watch_codes(tmp_path) == ["BRK-B"]
    all_sources = ["A", "BRK-B", "LXP", "OTHER"]
    assert apply_final_download_filter(all_sources, held_codes=[])[0] == all_sources
    filtered, excluded = apply_final_download_filter(
        all_sources + ["BRK.B"], held_codes=store.held_watch_codes(tmp_path),
        manual_csv="LXP")
    assert filtered == ["A", "OTHER"]
    assert excluded == {"BRK-B", "LXP"}


def test_manual_watch_only_commit_has_pair_trailers_and_does_not_change_pool(tmp_path, monkeypatch):
    import yfinance_data as authority
    root = official_repo(tmp_path)
    monkeypatch.setattr(authority, "DATA_ROOT", str(root))
    pool_before = (root / "us/breakout_follow_pool.csv").read_bytes()
    watch_before = store.parse_watch_csv(root / store.WATCH_COMPLETE)[0]
    authority.set_download_hold("A", "A:2026-10-26", "REQUEST_ERROR")
    watch_after = store.parse_watch_csv(root / store.WATCH_COMPLETE)[0]
    assert {k: v for k, v in watch_before.items() if k != "download_hold_reason"} == {
        k: v for k, v in watch_after.items() if k != "download_hold_reason"}
    current = authority.get_download_hold("A")
    assert current["download_hold_reason"] == "REQUEST_ERROR"
    assert (root / "us/breakout_follow_pool.csv").read_bytes() == pool_before
    assert git(root, "show", "--format=", "--name-only", "HEAD") == store.WATCH_COMPLETE
    message = git(root, "show", "-s", "--format=%B", "HEAD")
    _, digest = store.pool_identity(pd.read_csv(root / "us/breakout_follow_pool.csv"))
    assert "Watch-Source-Date: 2026-10-30" in message
    assert f"Watch-Codes-SHA256: {digest}" in message
    assert "Watch-BF-Version: 0.0.1" in message
    assert store.official_watch_for_week(root, "2026-10-26")[0]["download_hold_reason"] == "REQUEST_ERROR"
    authority.set_download_hold("A", "A:2026-10-26", "")
    assert authority.get_download_hold("A")["download_hold_reason"] == ""
    with pytest.raises(ValueError, match="identity"):
        authority.set_download_hold("A", "A:old-cycle", "INVALID")
    with pytest.raises(ValueError, match="identity"):
        authority.set_download_hold("LXP", "LXP:2026-10-26", "REQUEST_ERROR")


def test_stale_watch_vintage_rejected_before_replace(tmp_path, monkeypatch):
    import yfinance_data as authority
    root = official_repo(tmp_path)
    monkeypatch.setattr(authority, "DATA_ROOT", str(root))
    # A complete-week run has already staged a fresh Pool outside this local
    # official file; register_companion must read the REMOTE prior Watch.
    new_pool = pd.DataFrame([{"code": "A", "snapshot_date": "2026-11-06"}])
    source, digest = store.pool_identity(new_pool)
    obj = authority.BreakoutFollowPoolRun.weekend()
    monkeypatch.setattr(obj, "ensure_current_snapshot", lambda: new_pool)
    stage = root / "us/.new-watch.pending"
    store.watch_frame([{"code": "A", "watch_cycle_id": "A:2026-10-26",
                        "phase": "OBSERVING", "events": []}],
                      snapshot_date=source, pool_codes_hash=digest).to_csv(
                          stage, index=False, encoding="utf-8-sig")
    target = root / store.WATCH_COMPLETE
    obj.register_companion(target_path=str(target), staged_path=str(stage),
                           source_pool_date=source, source_pool_codes_hash=digest)
    assert obj._watch_companion["watch_version"]
    # An independent manual writer advances the same official Watch.
    authority.set_download_hold("A", "A:2026-10-26", "REQUEST_ERROR")
    now = target.read_bytes()
    def simulate_locked_publish(path, *, extra_paths=None, before_stage=None, bf_version=None):
        assert before_stage is not None
        before_stage()
    monkeypatch.setattr(authority, "_commit_pool", simulate_locked_publish)
    with pytest.raises(RuntimeError, match="changed since preparation"):
        obj.commit()
    assert target.read_bytes() == now
    assert stage.exists()



def test_midweek_projection_never_carries_manual_hold(tmp_path, monkeypatch):
    import yfinance_data as authority
    root = tmp_path / "no_git"
    (root / "us").mkdir(parents=True)
    monkeypatch.setattr(authority, "DATA_ROOT", str(root))
    pool = pd.DataFrame([{"code": "A", "snapshot_date": "2026-11-04"}])
    when, digest = store.pool_identity(pool)
    staged = root / "us/.midweek.pending"
    store.watch_frame([
        {"code": "A", "watch_cycle_id": "A:2026-10-26",
         "phase": "OBSERVING", "events": [],
         "download_hold_reason": "STALE_HOLD"},
    ], snapshot_date=when, pool_codes_hash=digest).to_csv(
        staged, index=False, encoding="utf-8-sig")
    target = root / store.WATCH_MIDWEEK
    run = authority.BreakoutFollowPoolRun.midweek()
    monkeypatch.setattr(run, "ensure_current_snapshot", lambda: pool)
    run.register_companion(target_path=str(target), staged_path=str(staged),
                           source_pool_date=when, source_pool_codes_hash=digest)
    assert store.parse_watch_csv(staged)[0]["download_hold_reason"] == ""
    assert run._watch_companion["watch_version"] is None



def test_real_managed_git_lock_rejects_stale_companion_before_replace(tmp_path, monkeypatch):
    """Exercise the real managed writer, not a mocked before_stage callback."""
    import yfinance_data as authority
    root = official_repo(tmp_path)
    monkeypatch.setattr(authority, "DATA_ROOT", str(root))

    next_pool = pd.DataFrame([{"code": "A", "snapshot_date": "2026-11-06"}])
    when, digest = store.pool_identity(next_pool)
    pending = root / "us/.stale-companion.pending"
    store.watch_frame([{
        "code": "A", "watch_cycle_id": "A:2026-10-26",
        "phase": "OBSERVING", "events": [],
    }], snapshot_date=when, pool_codes_hash=digest).to_csv(
        pending, index=False, encoding="utf-8-sig")

    run = authority.BreakoutFollowPoolRun.weekend()
    monkeypatch.setattr(run, "ensure_current_snapshot", lambda: next_pool)
    target = root / store.WATCH_COMPLETE
    run.register_companion(
        target_path=str(target), staged_path=str(pending),
        source_pool_date=when, source_pool_codes_hash=digest)
    staged_digest = run._watch_companion["sha"]

    authority.set_download_hold("A", "A:2026-10-26", "REQUEST_ERROR")
    published_head = git(root, "rev-parse", "origin/main")
    published_watch = target.read_bytes()

    def use_real_git_writer(_pool_path, *, extra_paths=None, before_stage=None, bf_version=None):
        authority._commit_managed_csv(
            extra_paths or [], message="stale run should never commit",
            before_stage=before_stage)

    monkeypatch.setattr(authority, "_commit_pool", use_real_git_writer)
    with pytest.raises(RuntimeError, match="changed since preparation"):
        run.commit()
    assert git(root, "rev-parse", "origin/main") == published_head
    assert target.read_bytes() == published_watch
    assert pending.exists()
    from hashlib import sha256
    assert sha256(pending.read_bytes()).hexdigest() == staged_digest



@pytest.mark.parametrize("reason", ["404", "True"])
def test_numeric_like_hold_survives_publish_read_and_resume(tmp_path, monkeypatch, reason):
    """A legal reason must never be inferred as a number or boolean by pandas."""
    import yfinance_data as authority

    root = official_repo(tmp_path)
    monkeypatch.setattr(authority, "DATA_ROOT", str(root))
    target = root / store.WATCH_COMPLETE
    pool_before = (root / "us/breakout_follow_pool.csv").read_bytes()
    row_before = store.parse_watch_csv(target)[0]

    authority.set_download_hold("A", "A:2026-10-26", reason)
    published = store.parse_watch_csv(target)[0]
    assert published["download_hold_reason"] == reason
    assert isinstance(published["download_hold_reason"], str)
    assert authority.get_download_hold("A")["download_hold_reason"] == reason
    assert store.held_watch_codes(root, required=True) == ["A"]
    assert store.official_watch_for_week(root, "2026-10-26")[0]["download_hold_reason"] == reason
    rows, version, _, _ = store.published_watch_state(root)
    assert version is not None and rows[0]["download_hold_reason"] == reason
    assert {key: value for key, value in published.items()
            if key != "download_hold_reason"} == {
                key: value for key, value in row_before.items()
                if key != "download_hold_reason"}

    # The same string-typed frame must be editable, not just readable.
    authority.set_download_hold("A", "A:2026-10-26", "")
    assert store.parse_watch_csv(target)[0]["download_hold_reason"] == ""
    assert authority.get_download_hold("A")["download_hold_reason"] == ""
    assert store.held_watch_codes(root, required=True) == []
    assert (root / "us/breakout_follow_pool.csv").read_bytes() == pool_before


def test_manual_hold_inherits_a5_version(tmp_path, monkeypatch):
    import yfinance_data as authority
    root = official_repo(tmp_path)
    monkeypatch.setattr(authority, "DATA_ROOT", str(root))
    pool_path = root / "us/breakout_follow_pool.csv"
    watch_path = root / store.WATCH_COMPLETE
    pool = pd.read_csv(pool_path, keep_default_na=False)
    pool["snapshot_date"] = "2026-11-06"
    when, digest = store.pool_identity(pool)
    pool.to_csv(pool_path, index=False)
    rows = store.parse_watch_csv(watch_path)
    store.watch_frame(rows, snapshot_date=when, pool_codes_hash=digest).to_csv(watch_path, index=False)
    git(root, "add", "us/breakout_follow_pool.csv", store.WATCH_COMPLETE)
    git(root, "commit", "-qm", f"paired A5\n\nWatch-Source-Date: {when}\nWatch-Codes-SHA256: {digest}\nWatch-BF-Version: 0.0.2")
    git(root, "push", "origin", "main")
    authority.set_download_hold("A", "A:2026-10-26", "REQUEST_ERROR")
    assert store.published_watch_record(root)["bf_version"] == "0.0.2"
    assert store.held_watch_codes(root, required=True) == ["A"]
    assert "Watch-BF-Version: 0.0.2" in git(root, "show", "-s", "--format=%B", "HEAD")
    before = git(root, "rev-parse", "HEAD")
    authority.set_download_hold("A", "A:2026-10-26", "REQUEST_ERROR")
    assert git(root, "rev-parse", "HEAD") == before

@pytest.mark.parametrize("ceiling,close", [
    (12.670000076293945, 15.020000457763672),
    (12.600000381469727, 18.100000381469727),
])
def test_frozen_prices_roundtrip_through_pair_companion_and_hold(
        tmp_path, monkeypatch, ceiling, close):
    import yfinance_data as authority

    root = official_repo(tmp_path, ceiling=ceiling, close=close)
    monkeypatch.setattr(authority, "DATA_ROOT", str(root))

    def assert_prices(row):
        assert float(row["original_ceiling"]).hex() == ceiling.hex()
        assert float(row["anchor_close"]).hex() == close.hex()

    target = root / store.WATCH_COMPLETE
    assert_prices(store.parse_watch_csv(target)[0])
    assert_prices(store.published_watch_record(root)["rows"][0])
    ctx = store.resolve_exit_watch_context(root, snapshot_date="2026-11-06",
                                           midweek=False, bf_version="0.0.1")
    assert ctx["mode"] == "normal"
    assert_prices(ctx["previous_watch"][0])
    for pool_row in (ctx["previous_pool"][0],
                     store.published_complete_pools(root, limit=1)[0]["rows"][0]):
        assert float(pool_row["ceiling"]).hex() == ceiling.hex()
        assert float(pool_row["latest_close"]).hex() == close.hex()

    # A subsequent Complete run rewrites the staged Watch to inherit holds.
    new_pool = pd.DataFrame([{"code": "A", "snapshot_date": "2026-11-06"}])
    source, digest = store.pool_identity(new_pool)
    run = authority.BreakoutFollowPoolRun.weekend()
    monkeypatch.setattr(run, "ensure_current_snapshot", lambda: new_pool)
    staged = root / "us/.precision.pending"
    store.watch_frame(ctx["previous_watch"], snapshot_date=source,
                      pool_codes_hash=digest).to_csv(staged, index=False, encoding="utf-8-sig")
    run.register_companion(target_path=str(target), staged_path=str(staged),
                           source_pool_date=source, source_pool_codes_hash=digest)
    assert_prices(store.parse_watch_csv(staged)[0])

    # Manual hold/resume are separate real writes of the existing official CSV.
    pool_bytes = (root / "us/breakout_follow_pool.csv").read_bytes()
    for reason in ("REQUEST_ERROR", ""):
        authority.set_download_hold("A", "A:2026-10-26", reason)
        row = store.published_watch_record(root)["rows"][0]
        assert row["download_hold_reason"] == reason
        assert_prices(row)
        assert_prices(store.parse_watch_csv(target)[0])
        assert (root / "us/breakout_follow_pool.csv").read_bytes() == pool_bytes
