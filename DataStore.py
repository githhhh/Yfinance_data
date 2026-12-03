import os
import pickle
import time
import pandas as pd
import yfinance as yf
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
from pathlib import Path
from stage2_screener import run_screener as run_stage2_screener, load_whitelist, WHITELIST_PATH
from data_providers import DataProviderFactory, YahooDataProvider
from data_providers.ohlcv_validation import (
    DataIntegrityError,
    MARKET_REFERENCE_SYMBOLS,
    validate_download_batch,
    validate_ohlcv_frame,
)
from market_universe import build_download_universe, pick_active_weekend_signal_codes
from pool_exit_watch_store import active_watch_codes, held_watch_codes

FILTER_SNAPSHOT_PATH = os.path.join("us", "stage2", "stage2_screener_filter.csv")
from importlib import import_module


RESULTS_PKL_DIR = "results_pkl"
BATCH_SIZE = 100          # smaller batches keep Yahoo responsive
MAX_WORKERS = 8         # more threads = faster, until Yahoo rate-limits
MAX_RETRIES = 1          # retry failed tickers a couple of times


def read_stock_list(stock_list_dir="us"):
    """Return the named strategy inputs that require market-data coverage."""
    source_directory = Path(stock_list_dir)
    tickers = build_download_universe(data_root=source_directory.parent)
    print(f"[Merge] Explicit download universe: {len(tickers)} unique tickers")
    return tickers


def download_single_stock(stock_code, period, interval):
    """Download data for a single stock using default Yahoo provider (legacy alias)."""
    provider = YahooDataProvider(
        batch_size=BATCH_SIZE, max_workers=MAX_WORKERS, max_retries=MAX_RETRIES
    )
    return provider.download_single_stock(stock_code, period=period, interval=interval)


def download_batch_stocks(tickers, period="1y", interval="1d"):
    """Download stock data in parallel batches using default Yahoo provider (legacy alias)."""
    provider = YahooDataProvider(
        batch_size=BATCH_SIZE, max_workers=MAX_WORKERS, max_retries=MAX_RETRIES
    )
    return provider.download_batch_stocks(
        tickers, period=period, interval=interval
    )


def save_stock_data(
    stock_data,
    save_dir=RESULTS_PKL_DIR,
    interval="1d",
    expected_symbols=None,
):
    """Validate, round-trip verify, then atomically publish a pickle file."""
    # Fail closed before touching the output file. This is the final provider-agnostic
    # guard against partial downloads or invalid OHLCV rows. Date freshness is
    # handled by analysis-stage sanitization, not PKL publication.
    validate_download_batch(
        stock_data,
        expected_symbols=expected_symbols,
    )

    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)
    filepath = get_stock_pkl_path(interval)
    temp_filepath = f"{filepath}.tmp"
    try:
        converted_data = {}
        for k, v in stock_data.items():
            # 美股不需要去掉.NS后缀，因为我们已经修改了read_stock_list
            new_key = k
            df_copy = v.copy()
            if not isinstance(df_copy.index.dtype, pd.DatetimeTZDtype):
                # 美股使用美国东部时区
                df_copy.index = pd.to_datetime(df_copy.index).tz_localize(
                    "US/Eastern", ambiguous="NaT", nonexistent="shift_forward"
                )
            converted_data[new_key] = df_copy.to_dict("split")

        # Write only to a temporary file first. The previously published PKL remains
        # untouched until the temp file has been read back and validated successfully.
        with open(temp_filepath, "wb") as f:
            pickle.dump(converted_data, f, protocol=pickle.HIGHEST_PROTOCOL)
            f.flush()
            os.fsync(f.fileno())

        round_trip_data = load_stock_data(temp_filepath)
        validate_download_batch(
            round_trip_data,
            expected_symbols=expected_symbols,
        )

        os.replace(temp_filepath, filepath)
        print(f"Saved stock data for {len(converted_data)} tickers to {filepath}")
        return filepath
    except Exception as e:
        if os.path.exists(temp_filepath):
            os.remove(temp_filepath)
        print(f"Error saving pickle file: {e}")
        return None


def load_stock_data(pickle_path):
    """Load stock data dict from pickle file and convert dicts in 'split' format to DataFrames if needed."""
    if not os.path.exists(pickle_path):
        print(f"Pickle file {pickle_path} does not exist.")
        return {}
    try:
        with open(pickle_path, "rb") as f:
            data = pickle.load(f)
        for k, v in data.items():
            if isinstance(v, dict) and set(v.keys()) == {"index", "columns", "data"}:
                data[k] = pd.DataFrame(**v)
        print(f"Loaded stock data for {len(data)} tickers from {pickle_path}")
        return data
    except Exception as e:
        print(f"Error loading pickle file: {e}")
        return {}


def get_stock_pkl_path(interval="1d"):
    date_suffix = datetime.now().strftime("%d%m%y")
    filename = f"stock_data_{date_suffix}_{interval}.pkl"
    filepath = os.path.join(RESULTS_PKL_DIR, filename)
    return filepath


def filter_downloaded_stock_data(
    stock_data, *, failed, expected_symbols, interval,
    failure_reasons=None, provider_name="Schwab", allowed_failed_symbols=None,
):
    """Shared per-symbol quarantine; always strictly validate surviving frames.

    Yahoo permits only explicitly classified failures to be excluded. Schwab
    retains its existing retry/failure policy by leaving allowed_failed_symbols
    unset. Neither may suppress missing indices or an empty equity universe.
    """
    expected = set(expected_symbols)
    actual = set(stock_data)
    failed_set = set(failed)
    if actual & failed_set:
        raise DataIntegrityError(
            f"{provider_name} symbols both downloaded and failed: {sorted(actual & failed_set)}"
        )
    unexpected = (actual | failed_set) - expected
    unreported = expected - (actual | failed_set)
    if unexpected:
        raise DataIntegrityError(f"{provider_name} unexpected symbols: {sorted(unexpected)}")
    if unreported:
        raise DataIntegrityError(f"{provider_name} unreported missing symbols: {sorted(unreported)}")
    if allowed_failed_symbols is not None:
        non_validation = sorted(failed_set - set(allowed_failed_symbols))
        if non_validation:
            raise DataIntegrityError(
                f"{provider_name} non-validation download failures: {non_validation[:50]}; "
                "refusing to publish incomplete PKL"
            )

    excluded = set(failed_set)
    reasons = failure_reasons or {}
    for symbol in sorted(failed_set):
        print(
            f"[{provider_name} Filter] {symbol}: filtered; "
            f"{reasons.get(symbol, 'provider returned no validated history')}"
        )

    valid = {}
    for symbol, data in stock_data.items():
        try:
            validate_ohlcv_frame(symbol, data)
        except DataIntegrityError as exc:
            excluded.add(symbol)
            print(f"[{provider_name} Filter] {exc}")
        else:
            valid[symbol] = data

    missing_references = sorted(set(MARKET_REFERENCE_SYMBOLS) - set(valid))
    if missing_references:
        raise DataIntegrityError(
            f"{provider_name} market reference missing or invalid: {missing_references}"
        )

    if not set(valid) - set(MARKET_REFERENCE_SYMBOLS):
        raise DataIntegrityError(f"{provider_name} batch has no valid equity symbols")
    validate_download_batch(valid, expected_symbols=valid.keys())
    print(
        f"[{provider_name} Filter] kept {len(valid)} symbols; "
        f"excluded {len(excluded)}: {sorted(excluded)}"
    )
    return valid, sorted(excluded)


def apply_final_download_filter(tickers, *, held_codes, manual_csv=""):
    """One final filter for all strategy sources and both 1D/1W providers."""
    from market_universe import _normalize_code
    manual = {_normalize_code(code) for code in manual_csv.split(",")}
    excluded = set(held_codes) | (manual - {None})
    return [code for code in tickers
            if _normalize_code(code) not in excluded], excluded


def filter_schwab_stock_data(
    stock_data, *, failed, expected_symbols, interval, failure_reasons=None
):
    """Compatibility wrapper for the existing Schwab filter entry point."""
    return filter_downloaded_stock_data(
        stock_data, failed=failed, expected_symbols=expected_symbols,
        interval=interval, failure_reasons=failure_reasons,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Download stock data')
    parser.add_argument('--exclude-tickers', default='', help='Manual-only comma-separated temporary download exclusions')
    parser.add_argument('--provider', default='yahoo', choices=['yahoo', 'schwab'], help='Data provider to use (yahoo, schwab)')
    parser.add_argument('--app-key', default=None, help='Schwab App Key (Client ID)')
    parser.add_argument('--app-secret', default=None, help='Schwab App Secret')
    parser.add_argument('--token-path', default=None, help='Path to schwab OAuth token json file')
    parser.add_argument('--callback-url', default=None, help='Schwab App Callback / Redirect URL')
    parser.add_argument('--period', default='2y', help='Data period (1y, 2y, etc.)')
    parser.add_argument('--interval', default='1d', help='Data interval (1d, 1wk, etc.)')
    parser.add_argument('--skip-screener', action='store_true', help='Skip the screener step')
    parser.add_argument('--screener-only', action='store_true', help='Only run the screener and merge, do not download')
    parser.add_argument('--min-eps-growth', type=int, default=150, help='Minimum EPS YoY growth for the screener')
    args = parser.parse_args()

    if not args.skip_screener:
        from eps_screener import run_screener as run_eps_screener
        # --- Stage2 Screener (必须先跑) ---
        print("\n[DataStore] Running Stage2 IBD Screener (must run first)...")
        count_s2, df_s2, tickers_s2 = run_stage2_screener(verbose=False)
        print(f"[DataStore] Stage2 Screener complete. Found {count_s2} stocks.\n")

        if args.screener_only and count_s2 == 0:
            raise RuntimeError("Stage2 screener failed or returned an empty whitelist")

        # --- EPS Screener (豁免，不做 Stage2 过滤) ---
        print(f"\n[DataStore] Running EPS Screener (min_eps_growth>={args.min_eps_growth}%) before download...")
        count, df, new_tickers = run_eps_screener(min_eps_growth=args.min_eps_growth, verbose=False)
        print(f"[DataStore] EPS Screener complete. Found {count} stocks.\n")

        # --- 52-Week New High Screener ---
        try:
            from importlib import import_module
            mod_52wk = import_module("52_wk_new_high_screener")
            print("[DataStore] Running 52-Week New High Screener...")
            count_52, df_52, tickers_52 = mod_52wk.run_screener(verbose=False)
            print(f"[DataStore] 52-Week New High Screener complete. Found {count_52} stocks (after Stage2 filter).\n")
        except Exception as e:
            print(f"[DataStore] 52-Week New High Screener failed: {e}\n")
            if args.screener_only:
                raise

        # --- Weekly Volume Breakout Screener ---
        try:
            from importlib import import_module
            mod_weekly_vol = import_module("weekly_vol_screener")
            print("[DataStore] Running Weekly Volume Breakout Screener...")
            count_vol, df_vol, tickers_vol = mod_weekly_vol.run_screener(verbose=False)
            print(f"[DataStore] Weekly Volume Breakout Screener complete. Found {count_vol} stocks (after Stage2 filter).\n")
        except Exception as e:
            print(f"[DataStore] Weekly Volume Breakout Screener failed: {e}\n")
            if args.screener_only:
                raise
    else:
        print("\n[DataStore] Skipping Screener phase (--skip-screener specified).\n")

    if args.screener_only:
        if args.skip_screener:
            parser.error("--screener-only and --skip-screener are mutually exclusive")
        print("[DataStore] Exiting early (--screener-only specified).")
        exit(0)

    # Fallback 机制: 检查 Stage2 白名单是否存在
    stage2_available = load_whitelist() is not None
    if stage2_available:
        # 正常路径: explicit input union; each source keeps its own screening semantics.
        tickers = read_stock_list()
        if tickers:
            # 写入 Fallback 快照
            os.makedirs(os.path.dirname(FILTER_SNAPSHOT_PATH), exist_ok=True)
            pd.DataFrame({'code': tickers}).to_csv(FILTER_SNAPSHOT_PATH, index=False)
            print(f"[DataStore] Fallback 快照已更新: {FILTER_SNAPSHOT_PATH} ({len(tickers)} 只)")
    else:
        # Fallback 路径: Stage2 失败，读取上次快照
        print(f"[DataStore] ⚠️  Stage2 白名单不存在，启用 Fallback...")
        if os.path.exists(FILTER_SNAPSHOT_PATH):
            fallback_df = pd.read_csv(FILTER_SNAPSHOT_PATH)
            tickers = fallback_df['code'].dropna().astype(str).tolist()
            if len(tickers) > 1500:
                tickers = tickers[:1500]
            print(f"[DataStore] Fallback 读取 {FILTER_SNAPSHOT_PATH}: {len(tickers)} 只")
        else:
            tickers = read_stock_list()
            print(f"[DataStore] Fallback 快照不存在，使用显式输入集合: {len(tickers)} 只")

    # Final 1D eligibility guard: Stage2 fallback must not drop this week's
    # complete-week BF signals. Preserve original pick ordering and behavior.
    if args.interval == "1d":
        protected = pick_active_weekend_signal_codes()
        original = set(tickers)
        tickers = list(dict.fromkeys([*tickers, *protected]))
        added = sorted(set(protected) - original)
        if added:
            print(f"[Weekend Pick] restored {len(added)} BF signals: {added[:20]}")

    # Restore active Watch codes after BOTH normal and fallback picks, for 1d/1wk.
    watch_codes = active_watch_codes(required=True)
    initial = set(tickers)
    tickers = list(dict.fromkeys([*tickers, *watch_codes]))
    restored = sorted(set(watch_codes) - initial)
    if restored:
        print(f"[BF Pool Exit Watch] restored {len(restored)} active codes: {restored[:20]}")

    # Final eligibility applies after Stage2, fallback, Pool and Watch unions.
    # The optional CLI exclusion is opt-in for manual recovery only.
    tickers, excluded = apply_final_download_filter(
        tickers, held_codes=held_watch_codes(required=True),
        manual_csv=args.exclude_tickers,
    )
    if excluded:
        print(f"[Watch download hold] excluded: {sorted(excluded)}")

    if not tickers:
        print("No tickers to download.")
    else:
        # 静默加入指数，确保不写入任何 CSV 中
        index_tickers = ["^GSPC", "^IXIC", "^DJI"]
        for idx in reversed(index_tickers):
            if idx in tickers:
                tickers.remove(idx)
            tickers.insert(0, idx)

        provider = DataProviderFactory.get_provider(
            provider_type=args.provider,
            app_key=args.app_key,
            app_secret=args.app_secret,
            token_path=args.token_path,
            callback_url=args.callback_url,
        )
        stock_data, failed = provider.download_batch_stocks(
            tickers, period=args.period, interval=args.interval
        )

        stock_data, _excluded = filter_downloaded_stock_data(
            stock_data,
            failed=failed,
            expected_symbols=tickers,
            interval=args.interval,
            failure_reasons=provider.failure_reasons,
            provider_name=args.provider.capitalize(),
            allowed_failed_symbols=(
                provider.allowed_failure_symbols if args.provider == "yahoo" else None
            ),
        )
        expected_saved_symbols = list(stock_data)

        save_path = save_stock_data(
            stock_data,
            interval=args.interval,
            expected_symbols=expected_saved_symbols,
        )
        if not save_path:
            raise RuntimeError("Failed to save validated market-data PKL")

        loaded_data = load_stock_data(save_path)
        validate_download_batch(
            loaded_data,
            expected_symbols=expected_saved_symbols,
        )
        print(
            f"[DataStore] Integrity verification passed after PKL round-trip: "
            f"{len(loaded_data)} tickers"
        )
