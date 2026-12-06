"""Publication contract tests use isolated temporary Git histories."""
import subprocess

import pandas as pd
import pytest
import pool_exit_watch_store as store


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def publish(root, day, version, codes, rows, proof=None):
    pool = pd.DataFrame({"code": codes, "snapshot_date": day})
    _, digest = store.pool_identity(pool)
    pool.to_csv(root / "us/breakout_follow_pool.csv", index=False)
    store.watch_frame(rows, snapshot_date=day, pool_codes_hash=digest).to_csv(
        root / store.WATCH_COMPLETE, index=False)
    git(root, "add", ".")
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
