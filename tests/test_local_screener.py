import subprocess
import sys
from pathlib import Path

import pytest

from scripts import run_local_screener as runner


def write_snapshot(root, code):
    for relative in runner.SCREENER_PATHS:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        columns = runner.SCREENER_COLUMNS[relative]
        row = [code if col == "code" else "" for col in columns]
        path.write_text(",".join(columns) + "\n" + ",".join(row) + "\n",
                        encoding="utf-8")


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    write_snapshot(tmp_path, "OLD")
    monkeypatch.setattr(runner, "git", lambda root, *args:
                        "main" if args == ("branch", "--show-current") else
                        "base" if args[0] == "rev-parse" else "")
    return tmp_path


def test_success_publishes_only_four_inputs(checkout, monkeypatch):
    calls = []
    def scan(*args, cwd, **kwargs):
        write_snapshot(cwd, "NEW")
    def publish(paths, *, message, before_stage):
        calls.append(paths)
        assert all("OLD" in Path(path).read_text() for path in paths)
        before_stage()
    monkeypatch.setattr(runner.subprocess, "run", scan)
    assert runner.refresh(checkout, publish) == 0
    assert calls == [[str(checkout / p) for p in runner.SCREENER_PATHS]]
    assert all("NEW" in Path(path).read_text() for path in calls[0])


@pytest.mark.parametrize("failure", ["query", "partial", "missing_schema"])
def test_failed_scan_never_publishes_partial_outputs(checkout, monkeypatch, failure):
    def scan(*args, cwd, **kwargs):
        write_snapshot(cwd, "NEW")
        if failure == "query":
            raise subprocess.CalledProcessError(1, "scan")
        path = cwd / runner.SCREENER_PATHS[-1]
        if failure == "partial":
            path.unlink()
        else:
            path.write_text("ticker\nNEW\n")
    monkeypatch.setattr(runner.subprocess, "run", scan)
    assert runner.refresh(checkout, lambda *a, **k: pytest.fail("published")) == 3
    assert all("OLD" in (checkout / p).read_text() for p in runner.SCREENER_PATHS)


def test_legitimate_empty_candidates_are_valid(checkout):
    for relative in runner.SCREENER_PATHS[1:]:
        (checkout / relative).write_text(",".join(runner.SCREENER_COLUMNS[relative]) + "\n")
    runner.validate_snapshot(checkout)


def test_publication_failure_is_not_stale_success(checkout, monkeypatch):
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, cwd, **k: write_snapshot(cwd, "NEW"))
    def fail(*a, **k):
        raise RuntimeError("push failed")
    with pytest.raises(RuntimeError, match="push failed"):
        runner.refresh(checkout, fail)


def test_download_import_has_no_tradingview_dependency():
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-c",
        "import sys; sys.modules['tradingview_screener'] = None; "
        "import DataStore; from stage2_screener import load_whitelist; "
        "assert callable(DataStore.read_stock_list) and callable(load_whitelist)"],
        cwd=root, check=True)


def test_remote_drift_prevents_copy(checkout, monkeypatch):
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, cwd, **k: write_snapshot(cwd, "NEW"))
    original_git = runner.git

    def publish(*args, before_stage, **kwargs):
        def drift(root, *args):
            if args == ("rev-parse", "origin/main"):
                return "advanced"
            return original_git(root, *args)
        monkeypatch.setattr(runner, "git", drift)
        before_stage()

    with pytest.raises(RuntimeError, match="changed during screening"):
        runner.refresh(checkout, publish)
    assert all("OLD" in (checkout / p).read_text() for p in runner.SCREENER_PATHS)


def test_real_git_publication_owns_only_screener_files(tmp_path, monkeypatch):
    import yfinance_data

    remote = tmp_path / "remote.git"
    root = tmp_path / "data"
    root.mkdir()
    subprocess.run(["git", "init", "--bare", str(remote)], check=True)
    runner.git(root, "init", "-b", "main")
    runner.git(root, "config", "user.name", "Fixture")
    runner.git(root, "config", "user.email", "fixture@example.invalid")
    write_snapshot(root, "OLD")
    # Simulate the actual CLI output in its isolated working directory.
    scanner = root / "DataStore.py"
    scanner.write_text(
        "from pathlib import Path\n"
        f"for name, cols in {runner.SCREENER_COLUMNS!r}.items():\n"
        "    row = ['NEW' if col == 'code' else '' for col in cols]\n"
        "    Path(name).write_text(','.join(cols) + '\\n' + ','.join(row) + '\\n')\n"
    )
    runner.git(root, "add", ".")
    runner.git(root, "commit", "-m", "baseline")
    runner.git(root, "remote", "add", "origin", str(remote))
    runner.git(root, "push", "-u", "origin", "main")
    monkeypatch.setattr(yfinance_data, "DATA_ROOT", str(root))

    assert runner.refresh(root, yfinance_data._commit_managed_csv) == 0
    assert runner.git(root, "rev-parse", "HEAD") == runner.git(root, "rev-parse", "origin/main")
    changed = runner.git(root, "diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD")
    assert set(changed.splitlines()) == set(runner.SCREENER_PATHS)
    assert not runner.git(root, "status", "--porcelain")


def test_failed_scan_rejects_remote_drift_instead_of_claiming_fallback(checkout, monkeypatch):
    original_git = runner.git
    fetched = False

    def drift(root, *args):
        nonlocal fetched
        if args == ("fetch", "--no-tags", "origin", "main"):
            fetched = True
        if fetched and args == ("rev-parse", "origin/main"):
            return "advanced"
        return original_git(root, *args)

    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "scan")

    monkeypatch.setattr(runner, "git", drift)
    monkeypatch.setattr(runner.subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="changed during screening"):
        runner.refresh(checkout, lambda *a, **k: pytest.fail("published"))
    assert all("OLD" in (checkout / p).read_text() for p in runner.SCREENER_PATHS)
