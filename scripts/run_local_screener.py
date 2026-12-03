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
# Existing published CSV headers. Do not silently accept a changed vendor
# response schema or a partially populated snapshot.
COMMON_COLUMNS = (
    "ticker", "code", "eps_growth", "vol_ratio_1w", "close", "open|1W",
    "high|1W", "low|1W", "volume|1W", "market_cap_basic", "sector", "industry",
)
SCREENER_COLUMNS = {
    SCREENER_PATHS[0]: (
        "ticker", "code", "close", "SMA10|1W", "SMA40|1W", "sector",
        "industry", "eps_yoy_growth", "price_52_week_high",
    ),
    SCREENER_PATHS[1]: COMMON_COLUMNS,
    SCREENER_PATHS[2]: (*COMMON_COLUMNS, "price_52_week_high", "High.All", "change|1W"),
    SCREENER_PATHS[3]: (*COMMON_COLUMNS, "change|1W"),
}
STALE_INPUTS = 3


def validate_snapshot(root: Path) -> None:
    for relative in SCREENER_PATHS:
        with (root / relative).open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            fields = reader.fieldnames or []
            if len(fields) != len(set(fields)) or set(fields) != set(SCREENER_COLUMNS[relative]):
                raise ValueError(f"Unexpected CSV schema: {relative}")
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
        raise RuntimeError("Local Screener requires a clean data checkout; inspect git status before retrying")


def refresh(root: Path, publish) -> int:
    assert_clean_main(root)
    git(root, "pull", "--ff-only", "origin", "main")
    base = git(root, "rev-parse", "HEAD")
    assert_clean_main(root)
    if base != git(root, "rev-parse", "origin/main"):
        raise RuntimeError("Local Screener refuses unpublished commits; inspect git log origin/main..HEAD before retrying")

    with tempfile.TemporaryDirectory(prefix="local-screener-") as directory:
        staging = Path(directory)
        (staging / "us" / "stage2").mkdir(parents=True)
        try:
            subprocess.run(
                [sys.executable, str(root / "DataStore.py"), "--screener-only",
                 "--min-eps-growth=150"], cwd=staging, check=True,
            )
            validate_snapshot(staging)
        except (subprocess.CalledProcessError, OSError, ValueError, csv.Error) as error:
            # The fallback must still match the current published checkout.
            git(root, "fetch", "--no-tags", "origin", "main")
            assert_clean_main(root)
            if (git(root, "rev-parse", "HEAD") != base
                    or git(root, "rev-parse", "origin/main") != base):
                raise RuntimeError("Data checkout changed during screening; sync and retry") from error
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

        try:
            publish([str(root / p) for p in SCREENER_PATHS],
                    message="Update Screener inputs [skip ci]", before_stage=prepare)
        except Exception:
            print("[LocalScreener] publication failed; no download should follow. "
                  "Inspect git status, git fetch origin main, and git log origin/main..HEAD. "
                  "Do not reset or push unreviewed changes; reconcile the four owned CSVs "
                  "before retrying.", file=sys.stderr)
            raise
    print("[LocalScreener] validated Screener inputs published")
    return 0


def main() -> int:
    sys.path.insert(0, str(ROOT))
    from yfinance_data import _commit_managed_csv

    return refresh(ROOT, _commit_managed_csv)


if __name__ == "__main__":
    raise SystemExit(main())
