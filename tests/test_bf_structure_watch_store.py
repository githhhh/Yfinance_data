"""Latest-only Structure Watch storage and real managed-publication regressions."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd
import pytest

import bf_structure_watch_store as structure
import pool_exit_watch_store as watch


def row(code="NA", **changes):
    value = 12.670000076293945
    result = dict.fromkeys(structure.STRUCTURE_COLUMNS)
    result.update(code=code, ceiling=value, ceiling_date="2026-11-02",
                  latest_close=value, vs_ceiling_pct=0., state="AWAITING_BREAKOUT",
                  gap_weeks=0)
    result.update(changes)
    return result


def payload(rows=None, *, failures=None, excluded=0):
    rows = [] if rows is None else rows
    return dict(rows=rows, rejected_count=len(rows) + excluded,
                excluded_count=excluded, failures=failures or {},
                pre_breakout_alert_min_pct=-5.)


def write_pool(root, kind="complete", when="2026-11-27", **extra):
    frame = pd.DataFrame([dict(code="POOL", snapshot_date=when, **extra)])
    path = root / structure.POOL_PATHS[kind]
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def publish(root, data, *, kind="complete", when="2026-11-27"):
    path = write_pool(root, kind, when)
    raw, meta = structure.build_artifacts(data, path.read_bytes(),
                                          kind=kind, bf_version="0.0.2")
    structure.replace_artifacts(root, raw, meta)
    return raw, meta


def test_empty_failure_missing_invalid_and_exact_price(tmp_path):
    (tmp_path / "us").mkdir()
    assert structure.load_structure_watch(tmp_path)["status"] == "MISSING"
    first = publish(tmp_path, payload([row()]))
    assert first == publish(tmp_path, payload([row()]))
    result = structure.load_structure_watch(tmp_path)
    assert result["status"] == "AVAILABLE"
    observed, = result["rows"]
    assert observed["code"] == "NA"
    assert observed["ceiling"].hex() == (12.670000076293945).hex()
    assert observed["default_visible"] is True  # exact 0% inclusive
    publish(tmp_path, payload([]))
    assert structure.load_structure_watch(tmp_path)["status"] == "EMPTY"
    publish(tmp_path, payload([], failures={"NA": "ValueError"}))
    assert structure.load_structure_watch(tmp_path)["status"] == "UNAVAILABLE"
    (tmp_path / structure.STRUCTURE_PATH).write_text("broken")
    assert structure.load_structure_watch(tmp_path)["status"] == "INVALID"


def test_latest_mode_digest_and_same_week_event_projection(tmp_path):
    (tmp_path / "us").mkdir()
    old = publish(tmp_path, payload([row()]))
    latest = write_pool(tmp_path, "midweek", "2026-11-30")
    assert structure.load_structure_watch(tmp_path)["status"] == "STALE"
    r = row("C", latest_close=13., vs_ceiling_pct=(13./row()["ceiling"]-1)*100,
            state="AWAITING_POOL_ENTRY", breakout_date="2026-11-09",
            last_loss_date="2026-11-23", last_reclaim_date="2026-11-30", gap_weeks=1)
    raw, meta = structure.build_artifacts(payload([r]), latest.read_bytes(),
                                          kind="midweek", bf_version="0.0.2")
    structure.replace_artifacts(tmp_path, raw, meta)
    exit_projection = {"available": True, "dates": {"complete": "2026-11-27", "midweek": "2026-11-30"},
                       "complete": [], "midweek": [{"code": "C", "phase": "PROVISIONAL_OUT",
                                                    "original_ceiling": 9.}]}
    got, = structure.load_structure_watch(tmp_path, exit_projection)["rows"]
    assert got["current_events"] == ["Reclaim"]
    assert got["gap_weeks"] == 1
    assert got["exit_phase"] == "PROVISIONAL_OUT" and got["exit_original_ceiling"] == 9.
    exit_projection["dates"]["midweek"] = "2026-11-25"
    assert structure.load_structure_watch(tmp_path, exit_projection)["rows"][0]["exit_link_available"] is False
    write_pool(tmp_path, "midweek", "2026-11-30", eps_yoy_growth=42)
    assert structure.load_structure_watch(tmp_path)["status"] == "STALE"
    assert old != (raw, meta)


def test_literal_ticker_nan_is_not_missing_code(tmp_path):
    (tmp_path / "us").mkdir()
    publish(tmp_path, payload([row("NAN")]))
    result = structure.load_structure_watch(tmp_path)
    assert result["status"] == "AVAILABLE"
    assert [r["code"] for r in result["rows"]] == ["NAN"]


@pytest.mark.parametrize("rows", [
    [row("POOL")], [row(), row()], [row(gap_weeks=-1)],
    [row(ceiling=float("nan"))], [row(ceiling_date="2026-12-07")],
    [row(float("nan"))], [row(None)], [row("nan")],
])
def test_invalid_observation_fails_closed_without_pool_changes(tmp_path, rows):
    (tmp_path / "us").mkdir()
    publish(tmp_path, payload(rows))
    assert structure.load_structure_watch(tmp_path)["status"] == "UNAVAILABLE"


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


@pytest.fixture
def official(tmp_path, monkeypatch):
    import yfinance_data as authority

    root = tmp_path / "data"
    (root / "us").mkdir(parents=True)
    git(root, "init", "-b", "main")
    git(root, "config", "user.email", "structure@example.invalid")
    git(root, "config", "user.name", "Structure test")
    path = write_pool(root, when="2026-11-20")
    source, digest = watch.pool_identity(pd.read_csv(path))
    watch.watch_frame([], snapshot_date=source, pool_codes_hash=digest).to_csv(
        root / watch.WATCH_COMPLETE, index=False, encoding="utf-8-sig")
    git(root, "add", "us")
    git(root, "commit", "-m", f"paired\n\nWatch-Source-Date: {source}\nWatch-Codes-SHA256: {digest}\nWatch-BF-Version: 0.0.2")
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)
    git(root, "remote", "add", "origin", str(remote))
    git(root, "push", "-u", "origin", "main")
    monkeypatch.setattr(authority, "DATA_ROOT", str(root))
    monkeypatch.setattr(authority, "BREAKOUT_FOLLOW_POOL_PATH", str(path))
    monkeypatch.setattr(authority, "BREAKOUT_FOLLOW_POOL_MIDWEEK_PATH",
                        str(root / structure.POOL_PATHS["midweek"]))
    monkeypatch.setattr(authority.SignalEPSLookup, "DEFAULT_CSV_PATH", str(root / "us/signal_eps_pit.csv"))
    monkeypatch.setattr(authority, "_enrich_signal_eps", lambda df: df)
    monkeypatch.setattr(authority, "enrich_pool_with_industry", lambda df: df)
    return root, remote, authority


def prepare(official, when, data, *, midweek=False):
    root, _, authority = official
    run = (authority.BreakoutFollowPoolRun.midweek() if midweek else
           authority.BreakoutFollowPoolRun.weekend())
    frame = pd.DataFrame([dict(code="POOL", snapshot_date=when)])
    run.save_snapshot(frame, bf_version="0.0.2")
    source, digest = watch.pool_identity(run.ensure_current_snapshot())
    target = root / (watch.WATCH_MIDWEEK if midweek else watch.WATCH_COMPLETE)
    staged = root / "us/.test-watch.pending"
    watch.watch_frame([], snapshot_date=source, pool_codes_hash=digest).to_csv(
        staged, index=False, encoding="utf-8-sig")
    run.register_companion(target_path=str(target), staged_path=str(staged),
                           source_pool_date=source, source_pool_codes_hash=digest,
                           bf_version="0.0.2")
    run.register_structure_companion(data)
    return run


def test_real_paired_commit_idempotence_and_failure_marker(official):
    root, _, _ = official
    data = payload([row()])
    prepare(official, "2026-11-27", data).commit()
    head = git(root, "rev-parse", "HEAD")
    assert head == git(root, "rev-parse", "origin/main")
    assert structure.load_structure_watch(root)["status"] == "AVAILABLE"
    assert watch.published_watch_record(root)["bf_version"] == "0.0.2"
    frozen = (root / watch.WATCH_COMPLETE).read_bytes()
    prepare(official, "2026-11-27", data).commit()
    assert git(root, "rev-parse", "HEAD") == head
    prepare(official, "2026-11-27", payload([], failures={"NA": "ValueError"})).commit()
    assert structure.load_structure_watch(root)["status"] == "UNAVAILABLE"
    assert (root / watch.WATCH_COMPLETE).read_bytes() == frozen
    assert set(git(root, "show", "--format=", "--name-only", "HEAD").splitlines()) == {
        structure.STRUCTURE_PATH, structure.STRUCTURE_META_PATH}
    assert watch.published_watch_record(root)["bf_version"] == "0.0.2"


def test_real_complete_midweek_latest_no_rollback(official):
    root, _, _ = official
    data = payload([row()])
    prepare(official, "2026-11-27", data).commit()
    prepare(official, "2026-11-30", data, midweek=True).commit()
    latest = [(root / p).read_bytes() for p in (structure.STRUCTURE_PATH, structure.STRUCTURE_META_PATH)]
    assert structure.load_structure_watch(root)["meta"]["snapshot_kind"] == "midweek"
    prepare(official, "2026-11-27", payload([])).commit()
    assert [(root / p).read_bytes() for p in (structure.STRUCTURE_PATH, structure.STRUCTURE_META_PATH)] == latest
    assert structure.load_structure_watch(root)["status"] == "AVAILABLE"


def test_dirty_structure_blocks_before_watch_replacement(official):
    root, _, _ = official
    data = payload([row()])
    prepare(official, "2026-11-27", data).commit()
    head = git(root, "rev-parse", "HEAD")
    frozen = (root / watch.WATCH_COMPLETE).read_bytes()
    (root / structure.STRUCTURE_PATH).write_text("unrelated dirty file")
    run = prepare(official, "2026-12-04", data)
    with pytest.raises(RuntimeError, match="dirty Structure Watch"):
        run.commit()
    assert git(root, "rev-parse", "HEAD") == head
    assert (root / watch.WATCH_COMPLETE).read_bytes() == frozen
    assert (root / structure.STRUCTURE_PATH).read_text() == "unrelated dirty file"


def test_same_mode_retry_owns_prior_structure_commit(official):
    root, remote, _ = official
    prepare(official, "2026-11-27", payload([row()])).commit()
    hook = remote / "hooks/pre-receive"
    hook.write_text("#!/bin/sh\nexit 1\n")
    hook.chmod(0o755)
    try:
        with pytest.raises(subprocess.CalledProcessError):
            prepare(official, "2026-11-27", payload([row("B")])).commit()
        assert git(root, "rev-parse", "HEAD") != git(root, "rev-parse", "origin/main")
    finally:
        hook.unlink()
    prepare(official, "2026-11-27", payload([], failures={"B": "ValueError"})).commit()
    assert git(root, "rev-parse", "HEAD") == git(root, "rev-parse", "origin/main")
    assert structure.load_structure_watch(root)["status"] == "UNAVAILABLE"


@pytest.fixture
def revision_baseline(official):
    root, _, _ = official
    pool_path = root / structure.POOL_PATHS["complete"]
    path = write_pool(root, latest_close=100.)
    date, digest = watch.pool_identity(pd.read_csv(path))
    raw = watch.watch_frame([{
        "code": "OUT", "watch_cycle_id": "OUT:2026-11-23", "phase": "OBSERVING",
        "original_ceiling": 12.670000076293945, "original_pool_date": "2026-11-20",
        "events": [{"id": "POOL_EXIT:2026-11-23", "type": "POOL_EXIT", "week": "2026-11-23"}],
        "download_hold_reason": "manually held",
    }], snapshot_date=date, pool_codes_hash=digest)
    watch_path = root / watch.WATCH_COMPLETE
    raw.to_csv(watch_path, index=False, encoding="utf-8-sig", lineterminator="\r\n")
    git(root, "add", "--", str(path), str(watch_path))
    git(root, "commit", "-m",
        f"Official Complete\n\nWatch-Source-Date: {date}\nWatch-Codes-SHA256: {digest}\nWatch-BF-Version: 0.0.2")
    git(root, "push", "origin", "main")
    return official, pool_path, watch_path


def prepare_revision(official, *, code="POOL", date="2026-11-27", bf_version="0.0.2", midweek=False):
    _, _, authority = official
    run = (authority.BreakoutFollowPoolRun.midweek() if midweek
           else authority.BreakoutFollowPoolRun.weekend())
    candidate = pd.DataFrame([dict(code=code, snapshot_date=date, latest_close=104.)])
    assert run.prepare_complete_revision(candidate, bf_version=bf_version) == date
    run.save_snapshot(candidate, bf_version=bf_version)
    run.register_structure_companion(payload([row("NOT-IN-POOL")]))
    return run


def test_complete_revision_reuses_unmodified_watch_and_paired_publisher(revision_baseline):
    official, pool_path, watch_path = revision_baseline
    root, _, _ = official
    old_pool, old_watch = pool_path.read_bytes(), watch_path.read_bytes()
    old_pair = watch.published_watch_record(root)
    run = prepare_revision(official)
    assert pool_path.read_bytes() == old_pool
    assert watch_path.read_bytes() == old_watch
    assert run.ensure_current_snapshot().iloc[0]["latest_close"] == 104.
    with pytest.raises(RuntimeError, match="explicit local finalization"):
        run.commit()
    run.commit_complete_revision(lambda: None)
    assert watch_path.read_bytes() == old_watch
    pair = watch.published_watch_record(root)
    assert pair["pair_sha"] != old_pair["pair_sha"]
    assert {k: v for k, v in pair.items() if k != "pair_sha"} == {
        k: v for k, v in old_pair.items() if k != "pair_sha"}
    assert watch.held_watch_codes(root) == ["OUT"]
    assert structure.load_structure_watch(root)["status"] == "AVAILABLE"
    assert set(git(root, "show", "--format=", "--name-only", "HEAD").splitlines()) == {
        structure.POOL_PATHS["complete"], structure.STRUCTURE_PATH, structure.STRUCTURE_META_PATH}
    head = git(root, "rev-parse", "HEAD")
    prepare_revision(official).commit_complete_revision(lambda: None)
    assert git(root, "rev-parse", "HEAD") == head
    assert watch.resolve_exit_watch_context(root, snapshot_date="2026-12-04",
                                            midweek=False, bf_version="0.0.2")["mode"] == "normal"
    assert watch.resolve_exit_watch_context(root, snapshot_date="2026-11-30",
                                            midweek=True, bf_version="0.0.2")["mode"] == "normal"


@pytest.mark.parametrize("options", [
    {"code": "DIFFERENT"}, {"date": "2026-11-20"}, {"date": "2026-11-26"},
    {"date": "2026-12-04"}, {"bf_version": "0.0.1"}, {"bf_version": "0.0.3"}, {"midweek": True},
])
def test_complete_revision_rejects_out_of_scope_snapshot(revision_baseline, options):
    official, pool_path, watch_path = revision_baseline
    root, _, _ = official
    old = (pool_path.read_bytes(), watch_path.read_bytes(), git(root, "rev-parse", "origin/main"))
    with pytest.raises(RuntimeError, match="Complete revision"):
        prepare_revision(official, **options)
    assert (pool_path.read_bytes(), watch_path.read_bytes(), git(root, "rev-parse", "origin/main")) == old


def test_complete_revision_rejects_changed_watch_before_pool_replacement(revision_baseline):
    official, pool_path, watch_path = revision_baseline
    root, _, authority = official
    old_pool = pool_path.read_bytes()
    run = prepare_revision(official)
    authority.set_download_hold("OUT", "OUT:2026-11-23", "new hold")
    head, official_watch = git(root, "rev-parse", "HEAD"), watch_path.read_bytes()
    with pytest.raises(RuntimeError, match="pair changed"):
        run.commit_complete_revision(lambda: None)
    assert git(root, "rev-parse", "origin/main") == head
    assert pool_path.read_bytes() == old_pool
    assert watch_path.read_bytes() == official_watch


def test_complete_revision_rejects_corrupt_published_pair(revision_baseline):
    official, _, watch_path = revision_baseline
    root, _, _ = official
    watch_path.write_text("corrupt")
    git(root, "add", "--", str(watch_path))
    git(root, "commit", "-m", "Unpaired Watch")
    git(root, "push", "origin", "main")
    with pytest.raises(RuntimeError, match="paired official Watch"):
        prepare_revision(official)


@pytest.mark.parametrize("failure", ["lost_ack", "unknown", "finalize"])
def test_complete_revision_remote_outcome_and_retry(revision_baseline, monkeypatch, failure):
    official, pool_path, watch_path = revision_baseline
    root, _, authority = official
    base = git(root, "rev-parse", "HEAD")
    old_pool, old_watch = pool_path.read_bytes(), watch_path.read_bytes()
    run = prepare_revision(official)
    real_run = subprocess.run
    pushed = False

    def interrupted_git(args, **kwargs):
        nonlocal pushed
        if args[:4] == ["git", "push", "origin", "HEAD:main"] and failure != "finalize":
            if failure == "lost_ack":
                real_run(args, **kwargs)
            pushed = True
            raise subprocess.CalledProcessError(1, args)
        if pushed and args[:2] == ["git", "fetch"] and failure == "unknown":
            raise subprocess.CalledProcessError(1, args)
        return real_run(args, **kwargs)

    finalized = []

    def finalize():
        if failure == "finalize":
            raise OSError("local write unavailable")
        finalized.append(True)

    with monkeypatch.context() as patches:
        patches.setattr(subprocess, "run", interrupted_git)
        if failure == "lost_ack":
            run.commit_complete_revision(finalize)
        else:
            match = "outcome unknown" if failure == "unknown" else "local finalization failed"
            with pytest.raises(RuntimeError, match=match):
                run.commit_complete_revision(finalize)
            run.discard_complete_revision()
    assert (watch_path.read_bytes() == old_watch)
    assert git(root, "rev-parse", "HEAD") != base
    if failure == "lost_ack":
        assert finalized == [True]
        assert git(root, "rev-parse", "HEAD") == git(root, "rev-parse", "origin/main")
        return

    with pytest.raises(RuntimeError, match="recovery pending"):
        authority.set_download_hold("OUT", "OUT:2026-11-23", "blocked")
    if failure == "unknown":
        assert git(root, "rev-parse", "origin/main") == base
        with pytest.raises(RuntimeError, match="Unpublished Complete revision withdrawn"):
            prepare_revision(official).commit_complete_revision(lambda: None)
        assert git(root, "rev-parse", "HEAD") == base
        assert pool_path.read_bytes() == old_pool
    accepted = git(root, "rev-parse", "origin/main")
    prepare_revision(official).commit_complete_revision(lambda: finalized.append(True))
    assert finalized == [True]
    if failure == "finalize":
        assert git(root, "rev-parse", "origin/main") == accepted
    authority.set_download_hold("OUT", "OUT:2026-11-23", "unblocked")


@pytest.mark.parametrize("writer", ["complete", "midweek", "eps"])
def test_pending_complete_revision_blocks_ordinary_pool_writes(revision_baseline, writer):
    official, pool_path, watch_path = revision_baseline
    root, _, authority = official
    head = git(root, "rev-parse", "HEAD")
    git(root, "update-ref", "refs/bf/complete-revision-pending", head)
    before = {p: p.read_bytes() for p in (root / "us").iterdir() if p.is_file()}
    if writer == "eps":
        update = authority.supplement_latest_pool_signal_eps
    else:
        run = (authority.BreakoutFollowPoolRun.weekend() if writer == "complete"
               else authority.BreakoutFollowPoolRun.midweek())
        update = lambda: run.save_snapshot(pd.DataFrame([dict(
            code="POOL", snapshot_date="2026-11-27", latest_close=104.)]), bf_version="0.0.2")
    with pytest.raises(RuntimeError, match="recovery pending"):
        update()
    assert {p: p.read_bytes() for p in (root / "us").iterdir() if p.is_file()} == before
    assert git(root, "rev-parse", "HEAD") == head
    assert git(root, "rev-parse", "origin/main") == head


def test_complete_revision_leaves_unrelated_pit_out_of_the_commit(revision_baseline):
    official, _, _ = revision_baseline
    root, _, authority = official
    pit = Path(authority._pit_store_path())
    pit.write_bytes(b"pre-existing staged PIT edit\n")
    git(root, "add", str(pit))
    prepare_revision(official).commit_complete_revision(lambda: None)
    assert pit.read_bytes() == b"pre-existing staged PIT edit\n"
    assert git(root, "diff", "--cached", "--name-only") == pit.relative_to(root).as_posix()
    assert pit.relative_to(root).as_posix() not in git(root, "show", "--format=", "--name-only", "HEAD")


def test_complete_revision_preserves_published_eps_and_requires_evidence_for_new_signal(official):
    from eps_pit import EPSResult, EPSStatus
    from eps_pit.store import EPSPITStore

    _, _, authority = official
    date = "2026-11-27"
    previous = pd.DataFrame([
        dict(code="KEPT", signal=True, eps_yoy_growth=None, eps_yoy_growth_source=None,
             eps_yoy_growth_status="expected_unavailable",
             eps_yoy_growth_missing_reason="NO_QUARTERLY_EPS", eps_growth_type=None),
        dict(code="NEW", signal=False),
    ])
    updated = pd.DataFrame([dict(code=code, signal=True, snapshot_date=date, eps_yoy_growth=900.)
                            for code in ("KEPT", "NEW")])
    store = EPSPITStore(authority._pit_store_path())
    store.upsert(EPSResult(code="NEW", snapshot_date="2026-11-28", status=EPSStatus.RESOLVED,
                           eps_yoy_growth=99., source="PIT", effective_date="2026-11-28"))
    with pytest.raises(ValueError, match="unresolved"):
        authority._validate_eps_publication_contract(
            authority._enrich_complete_revision_eps(updated, previous, source_date=date))
    store.upsert(EPSResult(code="NEW", snapshot_date=date, status=EPSStatus.RESOLVED,
                           eps_yoy_growth=42., source="PIT", effective_date=date))
    path = Path(authority._pit_store_path())
    before = path.read_bytes()
    revised = authority._enrich_complete_revision_eps(updated, previous, source_date=date)
    authority._validate_eps_publication_contract(revised)
    kept, new = revised.to_dict("records")
    assert kept["eps_yoy_growth_status"] == "expected_unavailable"
    assert kept["eps_yoy_growth_missing_reason"] == "NO_QUARTERLY_EPS"
    assert pd.isna(kept["eps_yoy_growth"]) and new["eps_yoy_growth"] == 42.
    assert path.read_bytes() == before
