#!/usr/bin/env bash
# Mirror the existing data-update.yml flow locally while allowing the OHLCV
# provider to be selected. Provider-specific throttling/auth stays in the
# provider implementation; validated data artifacts follow the same Git
# publication lifecycle as the existing Yahoo workflow.

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_REPO_ROOT="$(dirname "$SCRIPT_DIR")"
PROVIDER="${1:-}"

case "$PROVIDER" in
    yahoo|schwab) ;;
    *)
        echo "Usage: $0 {yahoo|schwab}" >&2
        exit 2
        ;;
esac

if [ "${YFINANCE_DATA_LOCAL_UPDATE_SOURCE_ONLY:-}" = "1" ]; then
    return 0 2>/dev/null || exit 0
fi

cd "$DATA_REPO_ROOT"

# Formal local updates must run from a checkout that can fast-forward to the
# authoritative main branch. Local developer changes/divergence fail closed.
if [ "$(git branch --show-current)" != "main" ] || [ -n "$(git status --porcelain)" ]; then
    echo "[LocalDataUpdate] requires a clean main checkout" >&2
    exit 1
fi
git pull --ff-only origin main
# Watch pairing and historical COMPLETE baselines require complete commit
# ancestry. Local depth-1 clones cannot authenticate the latest Pool/Watch.
if [ "$(git rev-parse --is-shallow-repository)" = "true" ]; then
    git fetch --unshallow --filter=blob:none origin main
fi
mkdir -p results_pkl

echo "[LocalDataUpdate] running screener and merge"
if python scripts/run_local_screener.py; then
    :
else
    rc=$?
    if [ "$rc" -ne 3 ]; then exit "$rc"; fi
    echo "[LocalDataUpdate] warning: using the previous validated Screener snapshot" >&2
fi

echo "[LocalDataUpdate] provider=$PROVIDER: running 2Y daily download"
python DataStore.py --provider="$PROVIDER" --period=2y --interval=1d --skip-screener

# The remote Yahoo workflow has an explicit 180~300s cooldown between daily and
# weekly downloads. Keep that behavior only when this local runner is explicitly
# used with Yahoo; Schwab pacing is owned by SchwabDataProvider.
if [ "$PROVIDER" = "yahoo" ]; then
    SLEEP_TIME=$((RANDOM % 121 + 180))
    echo "[LocalDataUpdate] waiting ${SLEEP_TIME}s for Yahoo Finance rate-limit cooldown"
    sleep "$SLEEP_TIME"
fi

echo "[LocalDataUpdate] provider=$PROVIDER: running 5Y weekly download"
python DataStore.py --provider="$PROVIDER" --period=5y --interval=1wk --skip-screener

echo "[LocalDataUpdate] updating Pine-compatible RS snapshot"
if ! python rs_snapshot.py; then
    echo "[LocalDataUpdate] warning: RS snapshot failed; continuing PKL publication" >&2
fi

TODAY=$(date +"%d%m%y")
echo "[LocalDataUpdate] keeping PKL files with suffix: $TODAY"
find results_pkl -name "*.pkl" ! -name "*${TODAY}*" -delete

echo "[LocalDataUpdate] publishing validated data artifacts"
python scripts/publish_owned.py --message "Update stock data [skip ci]" -- \
  results_pkl/ us/stage2/stage2_screener_filter.csv

echo "[LocalDataUpdate] validated PKL snapshots are ready for the strategy run"
