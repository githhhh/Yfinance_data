import subprocess
import sys
from pathlib import Path

import pytest

from scripts import run_local_screener as runner


def write_snapshot(root, code):
    for relative in runner.SCREENER_PATHS:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"code,close\n{code},100\n", encoding="utf-8")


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
        (checkout / relative).write_text("code,close\n")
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
