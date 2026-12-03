"""Refresh only the four Screener CSVs in the existing quant_env.
Exit 3: screening failed but the previous published inputs are usable.
Other failures stop the caller, including Git publication failures.
"""
from __future__ import annotations

import csv
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SCREENER_PATHS = (
    "us/stage2/stage2_whitelist.csv",
    "us/eps_growth_screener_results.csv",
    "us/52wk_new_high_results.csv",
    "us/weekly_vol_screener_results.csv",
)
STALE_INPUTS = 3


def validate_snapshot(root: Path) -> None:
    for relative in SCREENER_PATHS:
        with (root / relative).open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "code" not in reader.fieldnames:
                raise ValueError(f"Missing code column: {relative}")
            count = 0
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"Malformed CSV row: {relative}")
                if not row["code"].strip():
                    raise ValueError(f"Empty code: {relative}")
                count += 1
            if relative == SCREENER_PATHS[0] and not count:
                raise ValueError("Stage2 whitelist cannot be empty")


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def assert_clean_main(root: Path) -> None:
    if git(root, "branch", "--show-current") != "main":
        raise RuntimeError("Local Screener requires the main checkout")
    if git(root, "status", "--porcelain"):
        raise RuntimeError("Local Screener requires a clean data checkout")


def refresh(root: Path, publish) -> int:
    assert_clean_main(root)
    git(root, "pull", "--ff-only", "origin", "main")
    base = git(root, "rev-parse", "HEAD")
    if base != git(root, "rev-parse", "origin/main"):
        raise RuntimeError("Local Screener refuses unpublished commits")

    with tempfile.TemporaryDirectory(prefix="local-screener-") as directory:
        staging = Path(directory)
        (staging / "us" / "stage2").mkdir(parents=True)
        try:
            subprocess.run(
                [sys.executable, str(root / "DataStore.py"), "--screener-only",
                 "--min-eps-growth=150"], cwd=staging, check=True,
            )
            validate_snapshot(staging)
        except (subprocess.CalledProcessError, OSError, ValueError) as error:
            assert_clean_main(root)
            if git(root, "rev-parse", "HEAD") != base:
                raise RuntimeError("Data checkout changed during screening") from error
            validate_snapshot(root)
            print(f"[LocalScreener] screening failed; retaining published inputs: {error}",
                  file=sys.stderr)
            return STALE_INPUTS

        def prepare() -> None:
            # Existing publisher fetches origin/main and holds the Git lock.
            assert_clean_main(root)
            if (git(root, "rev-parse", "HEAD") != base
                    or git(root, "rev-parse", "origin/main") != base):
                raise RuntimeError("Data checkout changed during screening; retry")
            for relative in SCREENER_PATHS:
                shutil.copyfile(staging / relative, root / relative)

        publish([str(root / p) for p in SCREENER_PATHS],
                message="Update Screener inputs [skip ci]", before_stage=prepare)
    print("[LocalScreener] validated Screener inputs published")
    return 0


def main() -> int:
    sys.path.insert(0, str(ROOT))
    from yfinance_data import _commit_managed_csv

    return refresh(ROOT, _commit_managed_csv)


if __name__ == "__main__":
    raise SystemExit(main())
