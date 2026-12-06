"""Publication contract tests use isolated temporary Git histories."""
import subprocess

import pandas as pd
import pytest
import pool_exit_watch_store as store


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def publish(root, day, version, codes, rows, proof=None, *, midweek=False, signal=None):
    pool = pd.DataFrame({"code": codes, "snapshot_date": day})
    if signal is not None:
        from dashboard.data_utils import REQUIRED_CORE_FIELDS
        for field in REQUIRED_CORE_FIELDS - set(pool.columns):
            pool[field] = None
        pool["signal"] = signal
        pool["latest_close"] = 100
    _, digest = store.pool_identity(pool)
    pool_path, watch_path = store._pair_paths(midweek)
    pool.to_csv(root / pool_path, index=False)
    store.watch_frame(rows, snapshot_date=day, pool_codes_hash=digest).to_csv(
        root / watch_path, index=False)
    git(root, "add", "us", "results_pkl")
    message = f"snapshot\n\nWatch-Source-Date: {day}\nWatch-Codes-SHA256: {digest}\nWatch-BF-Version: {version}"
    if proof is not None:
        message += "\n" + store.recomputed_baseline_trailer(proof)
    git(root, "commit", "-qm", message)
    git(root, "update-ref", "refs/remotes/origin/main", "HEAD")
    return git(root, "rev-parse", "HEAD")


@pytest.fixture
def archive(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.name", "test")
    git(tmp_path, "config", "user.email", "test@example.invalid")
    (tmp_path / "us").mkdir()
    (tmp_path / "results_pkl").mkdir()
    for period in ("1d", "1wk"):
        (tmp_path / f"results_pkl/stock_data_281126_{period}.pkl").write_bytes(b"archive fixture")
    ref = publish(tmp_path, "2026-11-27", "0.0.2", ["OLD"], [])
    return tmp_path, ref


def proof(ref, codes):
    _, digest = store.pool_identity(pd.DataFrame({"code": codes, "snapshot_date": "2026-11-27"}))
    return dict(date="2026-11-27", bf_version="0.0.3", archive_ref=ref,
                codes=codes, codes_sha256=digest)


@pytest.mark.parametrize("baseline,current,valid", [
    (["B"], ["B"], True), (["A", "B"], ["B"], False),
])
def test_empty_watch_requires_membership_evidence(archive, baseline, current, valid):
    root, ref = archive
    publish(root, "2026-12-04", "0.0.3", current, [], proof(ref, baseline))
    if valid:
        store.validate_published_cutover(root)
        assert store.resolve_exit_watch_context(root, snapshot_date="2026-12-11",
                   midweek=False, bf_version="0.0.3")["mode"] == "normal"
    else:
        with pytest.raises(ValueError, match="recomputed baseline exits"):
            store.validate_published_cutover(root)


@pytest.mark.parametrize("field,value", [
    ("bf_version", "0.0.2"), ("date", "2026-11-20"), ("archive_ref", "HEAD"), ("codes_sha256", "bad"),
])
def test_bad_pit_proof_rejected(archive, field, value):
    root, ref = archive
    invalid = proof(ref, ["B"])
    invalid[field] = value
    publish(root, "2026-12-04", "0.0.3", ["B"], [], invalid)
    with pytest.raises(ValueError):
        store.validate_published_cutover(root)


def test_real_exit_and_missing_proof(archive):
    root, ref = archive
    rows = [dict(code="A", phase="AWAITING_DATA", original_pool_date="2026-11-27",
                 events=[])]
    publish(root, "2026-12-04", "0.0.3", ["B"], rows)
    with pytest.raises(ValueError, match="no verified"):
        store.validate_published_cutover(root)
    # Add the actual proof as part of a corrected same-week pair; force a real
    # Watch change so the proof belongs to a pair commit, not a code-only commit.
    rows[0]["original_ceiling"] = 100
    publish(root, "2026-12-04", "0.0.3", ["B"], rows, proof(ref, ["A", "B"]))
    store.validate_published_cutover(root)


def test_pages_checks_active_payload_not_unused_old_midweek(archive):
    import json
    from dashboard.validate_release import validate_release
    root, ref = archive
    # Old history is legal when not used by the production build.
    pd.DataFrame({"code": ["OLD"], "snapshot_date": "2026-11-25"}).to_csv(
        root / "us/breakout_follow_pool_midweek.csv", index=False)
    git(root, "add", ".")
    git(root, "commit", "-qm", "old midweek\n\nWatch-BF-Version: 0.0.2")
    publish(root, "2026-12-04", "0.0.3", ["B"], [], proof(ref, ["B"]))
    site = root / "_site"
    (site / "data").mkdir(parents=True)
    meta = dict(complete_snapshot_date="2026-12-04", midweek_available=False)
    payload = dict(available=True, dates={"complete": "2026-12-04"}, complete=[],
                   midweek_fallback=True, structure={"meta": None, "status": "MISSING"})
    def validate():
        (site / "data/dashboard.json").write_text(json.dumps({"meta": meta}))
        (site / "data/pool_exit_watch.json").write_text(json.dumps(payload))
        validate_release(root, site)
    validate()
    meta.update(midweek_available=True, midweek_baseline_available=True)
    with pytest.raises(ValueError, match="different BF generation"):
        validate()
    meta["midweek_baseline_available"] = False
    with pytest.raises(ValueError, match="different BF generation"):
        validate()
    meta["midweek_available"] = False
    payload["structure"] = {"meta": {"snapshot_kind": "complete", "bf_version": "0.0.2"},
                            "status": "AVAILABLE"}
    with pytest.raises(ValueError, match="Structure/Pool BF version"):
        validate()


@pytest.mark.parametrize("day", ["2026-11-27", "2026-12-04"])
def test_legacy_rollback_cannot_bypass_version_contract(archive, day):
    root, ref = archive
    publish(root, day, "0.0.1", ["B"], [])
    with pytest.raises(ValueError, match="generation rollback"):
        store.validate_published_cutover(root)


def test_unverified_cutover_cannot_be_hidden_by_next_week(archive):
    root, ref = archive
    publish(root, "2026-12-04", "0.0.3", ["B"], [])
    publish(root, "2026-12-11", "0.0.3", ["C"], [])
    with pytest.raises(ValueError, match="no verified"):
        store.validate_published_cutover(root)


def test_verified_cutover_survives_later_watch_evolution(archive):
    root, ref = archive
    publish(root, "2026-12-04", "0.0.3", ["B"], [], proof(ref, ["B"]))
    publish(root, "2026-12-11", "0.0.3", ["C"], [
        dict(code="B", phase="AWAITING_DATA", original_pool_date="2026-12-04", events=[])
    ])
    store.validate_published_cutover(root)


def build_fixture_site(root, monkeypatch):
    from datetime import date
    import dashboard.build_static as builder
    import json
    monkeypatch.setattr(builder, "PROJECT_ROOT", root)
    site = builder.build_site(root / "_site",
                              complete_path=root / "us/breakout_follow_pool.csv",
                              midweek_path=root / "us/breakout_follow_pool_midweek.csv",
                              window_date=date(2026, 12, 9))
    return (site, json.loads((site / "data/dashboard.json").read_text()),
            json.loads((site / "data/pool_exit_watch.json").read_text()))


def test_empty_midweek_watch_uses_pair_commit_even_when_csv_unchanged(archive, monkeypatch):
    from dashboard.validate_release import validate_release
    root, ref = archive
    publish(root, "2026-12-01", "0.0.2", ["OLD"], [], midweek=True, signal=False)
    publish(root, "2026-12-04", "0.0.3", ["B"], [], proof(ref, ["B"]), signal=False)
    sha = publish(root, "2026-12-08", "0.0.3", ["B"], [], midweek=True, signal=False)
    # Empty Watch is byte-identical; only its paired Pool changes.
    changed = git(root, "show", "--format=", "--name-only", sha).splitlines()
    assert store.WATCH_MIDWEEK not in changed
    assert store.pool_version(root, store.WATCH_MIDWEEK) == "0.0.2"
    assert store.published_watch_record(root, ref="HEAD", midweek=True)["pair_sha"] == sha
    site, dashboard, watch = build_fixture_site(root, monkeypatch)
    assert dashboard["meta"]["midweek_available"]
    assert watch["midweek"] == [] and not watch["midweek_fallback"]
    validate_release(root, site)


def test_hidden_invalid_midweek_pool_does_not_exempt_visible_exit_watch(archive, monkeypatch):
    from dashboard.validate_release import validate_release
    root, ref = archive
    publish(root, "2026-12-04", "0.0.3", ["B"], [], proof(ref, ["B"]), signal=False)
    publish(root, "2026-12-08", "0.0.2", ["C"], [
        dict(code="B", phase="PROVISIONAL_OUT", original_pool_date="2026-12-04", events=[])
    ], midweek=True, signal="invalid")
    site, dashboard, watch = build_fixture_site(root, monkeypatch)
    assert not dashboard["meta"]["midweek_available"]
    assert not watch["midweek_fallback"] and watch["midweek"][0]["code"] == "B"
    with pytest.raises(ValueError, match="Pages Midweek Watch/Pool version or identity mismatch"):
        validate_release(root, site)
    # A hidden Midweek Exit Watch does not exempt an independently visible
    # Structure projection that belongs to the same obsolete generation.
    import json
    watch["midweek_fallback"] = True
    watch["structure"] = {"meta": {"snapshot_kind": "midweek", "bf_version": "0.0.2"},
                          "status": "AVAILABLE"}
    (site / "data/pool_exit_watch.json").write_text(json.dumps(watch))
    with pytest.raises(ValueError, match="Pages Structure/Pool BF version mismatch"):
        validate_release(root, site)


def test_empty_midweek_watch_without_pair_trailers_rejected(archive, monkeypatch):
    from dashboard.validate_release import validate_release
    root, ref = archive
    publish(root, "2026-12-01", "0.0.2", ["OLD"], [], midweek=True, signal=False)
    publish(root, "2026-12-04", "0.0.3", ["B"], [], proof(ref, ["B"]), signal=False)
    # The version alone is insufficient: new Pool requires publication identity.
    pool = root / "us/breakout_follow_pool_midweek.csv"
    frame = pd.read_csv(pool)
    frame["snapshot_date"] = "2026-12-08"
    frame.to_csv(pool, index=False)
    git(root, "add", "us")
    git(root, "commit", "-qm", "unpaired\n\nWatch-BF-Version: 0.0.3")
    git(root, "update-ref", "refs/remotes/origin/main", "HEAD")
    site, dashboard, watch = build_fixture_site(root, monkeypatch)
    assert dashboard["meta"]["midweek_available"] and not watch["midweek_fallback"]
    with pytest.raises(RuntimeError, match="cannot read paired official Watch"):
        validate_release(root, site)
