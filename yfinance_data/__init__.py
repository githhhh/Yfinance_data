"""Run-scoped BreakoutFollow Pool contract consumed by ``quant_trade``.

The review projection itself lives in ``dashboard.services`` so Dashboard and
the compatibility API use the same current-left business rules.
"""

from __future__ import annotations

import io
import logging
import os
import subprocess
import tempfile
import time
from hashlib import sha256
from pathlib import Path

import pandas as pd

from pool_exit_watch_store import (COLUMNS, WATCH_COMPLETE, WATCH_MIDWEEK, pool_identity,
    published_complete_pools, official_watch_for_week, watch_was_ever_published,
    watch_frame, read_watch_frame, parse_watch_csv, published_watch_state, inherit_download_holds,
    active_watch_codes, published_watch_record, bf_version_tuple, commit_bf_version,
    resolve_exit_watch_context, official_watch_record_for_week, validate_complete_revision,
    validate_recomputed_baseline, recomputed_baseline_trailer, validate_published_cutover,
    archive_pkl_paths, pool_version)
from bf_snapshot import (
    BreakoutFollowPoolKind,
    classify_breakout_follow_pool,
    complete_snapshot_week,
    complete_target_week,
    is_valid_complete_baseline,
    monday_of_week,
)
from dashboard.services.bf_midweek_review import build_midweek_review_for_snapshots
from bf_structure_watch_store import (
    STRUCTURE_PATH, STRUCTURE_META_PATH, build_artifacts, latest_pool_identity,
    previous_structure_date, replace_artifacts,
)
from eps_pit import EPSResolveMode, EPSStatus, SignalEPSLookup, enrich_pool_with_signal_eps, get_signal_eps
from .pool_industry import enrich_pool_with_industry, load_industry_lookup


DATA_ROOT = str(Path(__file__).resolve().parents[1])
_COMPLETE_REVISION_PENDING_REF = "refs/bf/complete-revision-pending"
BREAKOUT_FOLLOW_POOL_PATH = os.path.join(DATA_ROOT, "us", "breakout_follow_pool.csv")
BREAKOUT_FOLLOW_POOL_MIDWEEK_PATH = os.path.join(
    DATA_ROOT, "us", "breakout_follow_pool_midweek.csv"
)
IBD_DOUBLE_BOTTOM_SNAPSHOT_PATH = os.path.join(
    DATA_ROOT, "us", "ibd_double_bottom_snapshot.csv"
)
IBD_DOUBLE_BOTTOM_SNAPSHOT_MIDWEEK_PATH = os.path.join(
    DATA_ROOT, "us", "ibd_double_bottom_snapshot_midweek.csv"
)

EPS_PUBLICATION_COLUMNS = (
    "eps_yoy_growth",
    "eps_yoy_growth_source",
    "eps_yoy_growth_status",
    "eps_yoy_growth_missing_reason",
    "eps_growth_type",
)
POOL_PRESENTATION_COLUMNS = (*EPS_PUBLICATION_COLUMNS, "sector", "industry")


def _is_truthy(value) -> bool:
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except Exception:
        pass
    if isinstance(value, bool):
        return value
    try:
        if int(value) == 1:
            return True
    except Exception:
        pass
    return str(value).strip().lower() in {"true", "1", "1.0"}


def _pool_codes(pool: pd.DataFrame) -> frozenset[str]:
    if "code" not in pool.columns:
        raise ValueError("BF Pool 缺少字段: ['code']")
    normalized = [
        str(value).strip()
        for value in pool["code"].dropna()
        if str(value).strip() and str(value).strip().lower() != "nan"
    ]
    if len(normalized) != len(set(normalized)):
        raise ValueError("BF Pool code 重复")
    return frozenset(normalized)


def _ensure_pool_industry_columns(pool: pd.DataFrame) -> pd.DataFrame:
    result = pool.copy()
    for column in ("sector", "industry"):
        if column not in result.columns:
            result[column] = pd.NA
    return result


def _reject_empty_pool_overwrite(path: str, candidate_codes: frozenset[str], *, name: str) -> None:
    if candidate_codes:
        return

    # The previous strategy-side guard always inspected the complete Pool,
    # including during a midweek run. Keep that protection in the authority:
    # an empty current-left snapshot must not clear a non-empty complete Pool
    # merely because this is the first midweek publication for the week.
    protected_paths = [path]
    if path != BREAKOUT_FOLLOW_POOL_PATH:
        protected_paths.append(BREAKOUT_FOLLOW_POOL_PATH)

    for protected_path in dict.fromkeys(protected_paths):
        if not os.path.exists(protected_path):
            continue
        try:
            existing = pd.read_csv(protected_path, dtype={"code": str}, keep_default_na=False, na_values=[""], encoding="utf-8-sig")
            existing_codes = _pool_codes(existing)
        except Exception as exc:
            raise RuntimeError(f"BF {name} Pool 候选为空且无法验证现有快照") from exc
        if existing_codes:
            raise RuntimeError(
                f"BF {name} Pool 保存拦截: 已发布 Pool 包含 {len(existing_codes)} 条记录，"
                "本轮候选为空"
            )


def _snapshot_digest(path: str) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def _write_pool_snapshot_atomically(pool: pd.DataFrame, path: str) -> None:
    """Replace a published Pool only after its complete CSV is written nearby."""
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, pending_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(path)}.",
        suffix=".pending",
        dir=directory,
    )
    os.close(fd)
    try:
        pool.to_csv(pending_path, index=False, encoding="utf-8-sig")
        os.replace(pending_path, path)
    except Exception:
        if os.path.exists(pending_path):
            os.unlink(pending_path)
        raise


def _pool_snapshot_date(path: str) -> str:
    if not os.path.exists(path):
        return ""
    try:
        pool = pd.read_csv(path, usecols=["snapshot_date"], encoding="utf-8-sig")
    except Exception:
        return ""
    if "snapshot_date" not in pool.columns:
        return ""
    dates = pool["snapshot_date"].dropna().astype(str).str.strip().str[:10]
    dates = dates[dates.ne("")]
    return str(dates.max()) if not dates.empty else ""


def _latest_pool_path_by_snapshot_date() -> tuple[str, str]:
    candidates = [
        (_pool_snapshot_date(BREAKOUT_FOLLOW_POOL_PATH), BREAKOUT_FOLLOW_POOL_PATH),
        (_pool_snapshot_date(BREAKOUT_FOLLOW_POOL_MIDWEEK_PATH), BREAKOUT_FOLLOW_POOL_MIDWEEK_PATH),
    ]
    candidates = [(snapshot_date, path) for snapshot_date, path in candidates if snapshot_date]
    if not candidates:
        raise FileNotFoundError("没有可用的 BF Pool snapshot_date")
    snapshot_date, path = max(candidates, key=lambda item: item[0])
    return path, snapshot_date


def _load_complete_actionable_codes(pool: pd.DataFrame) -> list[str]:
    required = {"code", "signal", "ibd_entry_valid", "ibd_entry_status"}
    missing = required.difference(pool.columns)
    if missing:
        raise ValueError(f"BF Pool 缺少字段: {sorted(missing)}")
    signal_mask = pool["signal"].map(_is_truthy)
    if pool.loc[signal_mask, "ibd_entry_valid"].isna().any():
        raise ValueError("BF Pool IBD enrichment 未完成")
    actionable = pool[signal_mask & pool["ibd_entry_status"].eq("ACTIONABLE")]
    codes = actionable["code"].dropna().astype(str).str.strip().tolist()
    codes.reverse()
    return codes


def _load_midweek_actionable_codes(midweek: pd.DataFrame) -> list[str]:
    complete = pd.DataFrame()
    if os.path.exists(BREAKOUT_FOLLOW_POOL_PATH):
        try:
            complete = pd.read_csv(
                BREAKOUT_FOLLOW_POOL_PATH,
                dtype={"code": str}, keep_default_na=False, na_values=[""],
                encoding="utf-8-sig",
            )
        except Exception as exc:
            logging.warning("BF complete Pool 不可用，本轮周中结果禁用 Carry: %s", exc)
    review = build_midweek_review_for_snapshots(midweek, complete)
    codes = list(review.actionable_codes)
    codes.reverse()
    return codes


def _signal_eps_missing_count(pool: pd.DataFrame) -> int:
    if "signal" not in pool.columns:
        return 0
    signal_mask = pool["signal"].map(_is_truthy)
    if "eps_yoy_growth" not in pool.columns:
        return int(signal_mask.sum())
    return int(pool.loc[signal_mask, "eps_yoy_growth"].isna().sum())


def _signal_eps_missing_codes(pool: pd.DataFrame) -> list[str]:
    if "signal" not in pool.columns or "code" not in pool.columns:
        return []
    signal_mask = pool["signal"].map(_is_truthy)
    if "eps_yoy_growth" in pool.columns:
        signal_mask = signal_mask & pool["eps_yoy_growth"].isna()
    missing = pool.loc[signal_mask, "code"]
    codes = {
        str(value).strip()
        for value in missing.dropna()
        if str(value).strip() and str(value).strip().lower() != "nan"
    }
    return sorted(codes)


def _signal_eps_provider_error_codes(pool: pd.DataFrame) -> list[str]:
    required = {"signal", "code", "eps_yoy_growth", "eps_yoy_growth_status"}
    if not required.issubset(pool.columns):
        return []
    signal_mask = pool["signal"].map(_is_truthy)
    error_mask = pool["eps_yoy_growth_status"].astype(str).eq(EPSStatus.PROVIDER_ERROR.value)
    missing_mask = pool["eps_yoy_growth"].isna()
    values = pool.loc[signal_mask & error_mask & missing_mask, "code"]
    return sorted({str(value).strip() for value in values.dropna() if str(value).strip()})


def _validate_eps_publication_contract(pool: pd.DataFrame) -> None:
    """Require complete EPS PIT metadata on every published signal row."""
    if "signal" not in pool.columns:
        return

    missing_columns = [
        column for column in EPS_PUBLICATION_COLUMNS if column not in pool.columns
    ]
    if missing_columns:
        raise ValueError(f"BF Pool EPS PIT publication 字段不完整: {missing_columns}")

    signal_mask = pool["signal"].map(_is_truthy)
    if not signal_mask.any():
        return

    signal_rows = pool.loc[signal_mask]
    raw_eps = signal_rows["eps_yoy_growth"]
    numeric_eps = pd.to_numeric(raw_eps, errors="coerce").replace(
        [float("inf"), float("-inf")],
        pd.NA,
    )
    invalid_eps = (
        raw_eps.notna()
        & raw_eps.astype(str).str.strip().ne("")
        & numeric_eps.isna()
    )
    if invalid_eps.any():
        codes = ", ".join(signal_rows.loc[invalid_eps, "code"].astype(str).tolist())
        raise ValueError(f"BF Pool EPS PIT publication EPS 非有限数值: {codes}")

    status = signal_rows["eps_yoy_growth_status"].astype("string").str.strip().str.lower()
    source = signal_rows["eps_yoy_growth_source"].astype("string").str.strip()
    reason = signal_rows["eps_yoy_growth_missing_reason"].astype("string").str.strip()

    resolved_mask = numeric_eps.notna()
    unresolved_mask = ~resolved_mask

    bad_resolved = resolved_mask & (
        status.ne(EPSStatus.RESOLVED.value)
        | status.isna()
        | source.isna()
        | source.eq("")
    )
    if bad_resolved.any():
        codes = ", ".join(signal_rows.loc[bad_resolved, "code"].astype(str).tolist())
        raise ValueError(f"BF Pool EPS PIT publication resolved 元数据不完整: {codes}")

    bad_resolved_reason = resolved_mask & reason.notna() & reason.ne("")
    if bad_resolved_reason.any():
        codes = ", ".join(
            signal_rows.loc[bad_resolved_reason, "code"].astype(str).tolist()
        )
        raise ValueError(
            f"BF Pool EPS PIT publication resolved 行不应有 missing_reason: {codes}"
        )

    bad_unresolved = unresolved_mask & (
        status.ne(EPSStatus.EXPECTED_UNAVAILABLE.value)
        | status.isna()
        | reason.isna()
        | reason.eq("")
    )
    if bad_unresolved.any():
        codes = ", ".join(signal_rows.loc[bad_unresolved, "code"].astype(str).tolist())
        raise ValueError(f"BF Pool EPS PIT publication unresolved 元数据不完整: {codes}")


def _clean_log_value(value) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def _signal_eps_status_items(pool: pd.DataFrame, status: EPSStatus) -> list[str]:
    required = {"signal", "code", "eps_yoy_growth_status"}
    if not required.issubset(pool.columns):
        return []
    signal_mask = pool["signal"].map(_is_truthy)
    status_mask = pool["eps_yoy_growth_status"].astype(str).eq(status.value)
    rows = pool.loc[signal_mask & status_mask].copy()
    items: list[str] = []
    for _, row in rows.sort_values("code").iterrows():
        code = _clean_log_value(row.get("code"))
        if not code:
            continue
        reason = _clean_log_value(row.get("eps_yoy_growth_missing_reason"))
        if reason:
            items.append(f"{code}({reason})")
        else:
            items.append(code)
    return items


def _format_signal_eps_status_items(items: list[str]) -> str:
    return ", ".join(items) if items else "none"


def _log_signal_eps_pit_summary(pool: pd.DataFrame) -> None:
    resolved = _signal_eps_status_items(pool, EPSStatus.RESOLVED)
    expected_unavailable = _signal_eps_status_items(pool, EPSStatus.EXPECTED_UNAVAILABLE)
    provider_error = _signal_eps_status_items(pool, EPSStatus.PROVIDER_ERROR)
    logging.info(
        "BF Pool signal EPS PIT summary: resolved=%s [%s]; "
        "expected_unavailable=%s [%s]; provider_error=%s [%s]",
        len(resolved),
        _format_signal_eps_status_items(resolved),
        len(expected_unavailable),
        _format_signal_eps_status_items(expected_unavailable),
        len(provider_error),
        _format_signal_eps_status_items(provider_error),
    )


def _enrich_signal_eps(pool: pd.DataFrame) -> pd.DataFrame:
    before = _signal_eps_missing_count(pool)
    enriched = enrich_pool_with_signal_eps(
        pool,
        refresh_missing=before > 0,
        mode=EPSResolveMode.LIVE,
        csv_path=_pit_store_path(),
    )
    after = _signal_eps_missing_count(enriched)
    repaired = before - after
    if repaired:
        logging.info("BF Pool signal EPS supplemented: %s repaired, %s unresolved", repaired, after)
    elif before:
        logging.warning("BF Pool signal EPS still missing after supplement: %s unresolved", after)

    unresolved_codes = _signal_eps_missing_codes(enriched)
    if unresolved_codes:
        logging.warning("BF Pool signal EPS unresolved codes: %s", ", ".join(unresolved_codes))

    _log_signal_eps_pit_summary(enriched)

    provider_error_codes = _signal_eps_provider_error_codes(enriched)
    if provider_error_codes:
        # Technical provider failures are different from a legitimate lack of
        # comparable EPS. Publishing here would silently make downstream Top3
        # selection exclude otherwise-valid candidates, so fail this run.
        codes = ", ".join(provider_error_codes)
        logging.error("BF Pool signal EPS provider failure: %s", codes)
        raise RuntimeError(f"BF Pool signal EPS provider failure: {codes}")
    return enriched


def _enrich_complete_revision_eps(pool: pd.DataFrame, official: pd.DataFrame, *,
                                  source_date: str) -> pd.DataFrame:
    """Keep published EPS facts and resolve new signals from the same-date PIT store."""
    if "signal" not in pool.columns:
        return pool
    _validate_eps_publication_contract(official)
    revised = pool.copy()
    columns = list(EPS_PUBLICATION_COLUMNS)
    signals = revised["signal"].map(_is_truthy)
    old_signals = official.loc[official["signal"].map(_is_truthy)].set_index("code")
    retained = signals & revised["code"].isin(old_signals.index)
    new_signals = signals & ~retained
    for col in columns:
        revised[col] = revised[col].astype(object) if col in revised else pd.NA
        if retained.any():
            revised.loc[retained, col] = revised.loc[retained, "code"].map(old_signals[col])
    if new_signals.any():
        # Untrusted preview EPS must not trigger a live refresh or be written
        # into PIT. A cache miss fails the normal EPS publication contract.
        cached = enrich_pool_with_signal_eps(
            revised.loc[new_signals].drop(columns=columns), csv_path=_pit_store_path(),
            mode=EPSResolveMode.REPLAY, refresh_missing=False, observation_date=source_date,
        )
        revised.loc[new_signals, columns] = cached[columns]
    return revised


def supplement_latest_pool_signal_eps() -> dict[str, object]:
    """Refresh missing signal EPS in the latest pool selected by snapshot_date."""
    assert_no_complete_revision_pending()
    path, snapshot_date = _latest_pool_path_by_snapshot_date()
    # EPS-only maintenance must not change the source prices later frozen by Watch.
    pool = pd.read_csv(path, dtype={"code": str}, keep_default_na=False, na_values=[""],
                       encoding="utf-8-sig", float_precision="round_trip")
    before = _signal_eps_missing_count(pool)
    enriched = _enrich_signal_eps(pool)
    _validate_eps_publication_contract(enriched)
    after = _signal_eps_missing_count(enriched)
    repaired = before - after
    if not enriched.equals(pool):
        enriched.to_csv(path, index=False, encoding="utf-8-sig")
    return {
        "path": path,
        "snapshot_date": snapshot_date,
        "before_missing": before,
        "after_missing": after,
        "repaired": repaired,
        "unresolved_codes": _signal_eps_missing_codes(enriched),
    }


class IbdDoubleBottomSnapshotRun:
    """Run-scoped publication contract for Double Bottom review snapshots."""

    REQUIRED_COLUMNS = {
        "code",
        "snapshot_date",
        "detection_path",
        "signal_type",
        "selection_eligible",
    }

    def __init__(self, *, _midweek: bool):
        self._midweek = _midweek
        self._published_digest: str | None = None

    @classmethod
    def weekend(cls) -> "IbdDoubleBottomSnapshotRun":
        return cls(_midweek=False)

    @classmethod
    def complete(cls) -> "IbdDoubleBottomSnapshotRun":
        """Backward-compatible alias for the weekend snapshot."""
        return cls.weekend()

    @classmethod
    def midweek(cls) -> "IbdDoubleBottomSnapshotRun":
        return cls(_midweek=True)

    @property
    def name(self) -> str:
        # Preserve the pre-existing public name while exposing weekend() as
        # the canonical constructor for the complete snapshot.
        return "midweek" if self._midweek else "complete"

    @property
    def path(self) -> str:
        if self._midweek:
            return IBD_DOUBLE_BOTTOM_SNAPSHOT_MIDWEEK_PATH
        return IBD_DOUBLE_BOTTOM_SNAPSHOT_PATH

    def _validate(self, snapshot: pd.DataFrame) -> None:
        missing = self.REQUIRED_COLUMNS.difference(snapshot.columns)
        if missing:
            raise ValueError(
                f"IBD Double Bottom {self.name} snapshot 缺少字段: {sorted(missing)}"
            )

        codes = [
            str(value).strip()
            for value in snapshot["code"].dropna()
            if str(value).strip() and str(value).strip().lower() != "nan"
        ]
        if len(codes) != len(set(codes)):
            raise ValueError(f"IBD Double Bottom {self.name} snapshot code 重复")

        if snapshot.empty:
            return

        dates = (
            snapshot["snapshot_date"]
            .dropna()
            .astype(str)
            .str.strip()
            .str[:10]
        )
        dates = dates[dates.ne("")]
        if len(dates) != len(snapshot) or dates.nunique() != 1:
            raise ValueError(
                f"IBD Double Bottom {self.name} snapshot snapshot_date 不一致"
            )

    def save_snapshot(
        self,
        snapshot: pd.DataFrame,
        *,
        snapshot_date: str,
    ) -> None:
        snapshot_date = str(snapshot_date).strip()[:10]
        try:
            normalized_date = pd.Timestamp(snapshot_date).strftime("%Y-%m-%d")
        except Exception as exc:
            raise ValueError(
                f"IBD Double Bottom {self.name} snapshot_date 非法: {snapshot_date}"
            ) from exc
        if normalized_date != snapshot_date:
            raise ValueError(
                f"IBD Double Bottom {self.name} snapshot_date 非法: {snapshot_date}"
            )

        published = snapshot.copy(deep=True)
        published["snapshot_date"] = snapshot_date
        self._validate(published)
        _write_pool_snapshot_atomically(published, self.path)
        self._published_digest = _snapshot_digest(self.path)

    def ensure_current_snapshot(self) -> pd.DataFrame:
        if self._published_digest is None:
            raise RuntimeError(
                f"IBD Double Bottom {self.name} snapshot 本轮尚未成功写入"
            )
        try:
            current_digest = _snapshot_digest(self.path)
        except OSError as exc:
            raise ValueError(
                f"IBD Double Bottom {self.name} snapshot 与本轮结果不一致"
            ) from exc
        if current_digest != self._published_digest:
            raise ValueError(
                f"IBD Double Bottom {self.name} snapshot 与本轮结果不一致"
            )
        snapshot = pd.read_csv(
            self.path,
            dtype={"code": str}, keep_default_na=False, na_values=[""],
            encoding="utf-8-sig",
        )
        self._validate(snapshot)
        return snapshot

    def commit(self) -> None:
        self.ensure_current_snapshot()
        _commit_managed_csv(
            self.path,
            message="Update IBD double bottom snapshot",
        )


class BreakoutFollowPoolRun:
    """Run-scoped access to the weekend or midweek BreakoutFollow Pool."""

    def __init__(self, *, _midweek: bool):
        self._midweek = _midweek
        self._published_digest: str | None = None
        self._watch_companion: dict | None = None
        self._structure_companion: dict | None = None
        self._published_bf_version = "0.0.1"
        self._complete_revision: dict | None = None
        self._revision_workspace: tempfile.TemporaryDirectory | None = None

    @classmethod
    def weekend(cls) -> "BreakoutFollowPoolRun":
        return cls(_midweek=False)

    @classmethod
    def midweek(cls) -> "BreakoutFollowPoolRun":
        return cls(_midweek=True)

    @property
    def name(self) -> str:
        return "midweek" if self._midweek else "weekend"

    @property
    def path(self) -> str:
        return BREAKOUT_FOLLOW_POOL_MIDWEEK_PATH if self._midweek else BREAKOUT_FOLLOW_POOL_PATH

    @property
    def _snapshot_path(self) -> str:
        if self._revision_workspace is not None:
            return str(Path(self._revision_workspace.name) / Path(self.path).name)
        return self.path

    def prepare_complete_revision(self, pool: pd.DataFrame, *, bf_version: str) -> str:
        """Capture the existing pair before enrichment or other writes."""
        if self._midweek or self._published_digest is not None or self._complete_revision is not None:
            raise RuntimeError("Complete revision requires a new Complete Pool run")
        self._complete_revision = validate_complete_revision(DATA_ROOT, pool, bf_version=bf_version)
        return self._complete_revision["source"]

    def discard_complete_revision(self) -> None:
        if self._revision_workspace is not None:
            self._revision_workspace.cleanup()
            self._revision_workspace = None

    def save_snapshot(self, pool: pd.DataFrame, *, bf_version: str | None = None,
                      baseline_proof=None, watch_rows=None) -> None:
        revision = self._complete_revision
        if revision is None:
            assert_no_complete_revision_pending()
        version = bf_version or "0.0.1"
        _assert_bf_version(version)
        if revision is not None:
            if self._published_digest is not None:
                raise RuntimeError("Complete revision Pool is already staged")
            validate_complete_revision(DATA_ROOT, pool, bf_version=version,
                                       baseline_pair_sha=revision["pair_sha"])
        if (Path(DATA_ROOT) / ".git").exists() and watch_was_ever_published(DATA_ROOT):
            existing = published_watch_record(DATA_ROOT)
            if self._midweek and existing["bf_version"] != version:
                raise ValueError("Midweek Pool version differs from Complete baseline")
            if bf_version_tuple(version) > bf_version_tuple(existing["bf_version"]) or baseline_proof is not None:
                source, _ = pool_identity(pool)
                ctx = resolve_exit_watch_context(DATA_ROOT, snapshot_date=source, midweek=self._midweek,
                                                 bf_version=version, rebaseline_authorized=True)
                if ctx["mode"] != "rebaseline" or watch_rows is None:
                    raise ValueError("BF cutover requires recomputed baseline and Watch")
                validate_recomputed_baseline(DATA_ROOT, baseline_proof, prior=ctx["prior_pair"],
                                             pool=pool, rows=watch_rows, bf_version=version)
        self._published_bf_version = version
        # Weekend and midweek intentionally share this exact publication path:
        # structure -> LIVE EPS PIT + industry -> publication invariant -> CSV.
        candidate_codes = _pool_codes(pool)
        _reject_empty_pool_overwrite(self.path, candidate_codes, name=self.name)
        if revision is None:
            pool = _enrich_signal_eps(pool)
        else:
            published_pool = subprocess.check_output(
                ["git", "-C", DATA_ROOT, "show", f'{revision["pair_sha"]}:us/breakout_follow_pool.csv'])
            official = pd.read_csv(io.BytesIO(published_pool), dtype={"code": str},
                                   keep_default_na=False, na_values=[""], float_precision="round_trip")
            pool = _enrich_complete_revision_eps(pool, official, source_date=revision["source"])
        pool = enrich_pool_with_industry(pool)
        pool = _ensure_pool_industry_columns(pool)
        _validate_eps_publication_contract(pool)
        if revision is not None:
            self._revision_workspace = tempfile.TemporaryDirectory(
                prefix=".bf-revision-", dir=Path(self.path).parent)
        try:
            _write_pool_snapshot_atomically(pool, self._snapshot_path)
            self._published_digest = _snapshot_digest(self._snapshot_path)
        except Exception:
            self.discard_complete_revision()
            raise

    def ensure_current_snapshot(self) -> pd.DataFrame:
        if self._published_digest is None:
            raise RuntimeError(f"BF {self.name} Pool 本轮快照尚未成功写入")
        try:
            current_digest = _snapshot_digest(self._snapshot_path)
        except OSError as exc:
            raise ValueError(f"BF {self.name} Pool 与本轮快照不一致") from exc
        if current_digest != self._published_digest:
            raise ValueError(f"BF {self.name} Pool 与本轮快照不一致")
        pool = pd.read_csv(self._snapshot_path, dtype={"code": str}, keep_default_na=False, na_values=[""],
                           encoding="utf-8-sig", float_precision="round_trip")
        _validate_eps_publication_contract(pool)
        return pool

    def load_actionable_codes(self) -> list[str]:
        pool = self.ensure_current_snapshot()
        if self._midweek:
            return _load_midweek_actionable_codes(pool)
        return _load_complete_actionable_codes(pool)

    def project_published_display_fields(self, preview: pd.DataFrame) -> pd.DataFrame:
        """Return a preview with display fields copied from this published snapshot."""
        preview_codes = _pool_codes(preview)
        published = self.ensure_current_snapshot()
        published_codes = _pool_codes(published)
        if preview_codes != published_codes:
            raise ValueError(f"BF {self.name} Preview code 集合与本轮权威 Pool 不一致")

        result = preview.copy()
        published_by_code = published.set_index("code")
        for column in POOL_PRESENTATION_COLUMNS:
            result[column] = (
                result["code"].map(published_by_code[column])
                if column in published_by_code.columns
                else pd.NA
            )
        return result

    def register_companion(self, *, target_path: str, staged_path: str,
                           source_pool_date: str, source_pool_codes_hash: str,
                           bf_version: str | None = None, baseline_pair_sha: str | None = None,
                           rebaseline: bool = False, baseline_proof: dict | None = None) -> None:
        """Bind one prepared CSV to this run's published Pool."""
        if self._complete_revision is not None:
            raise RuntimeError("Complete revision preserves the published Watch")
        bf_version = bf_version or "0.0.1"
        _assert_bf_version(bf_version)
        if bf_version != self._published_bf_version:
            raise ValueError("Watch and Pool BF versions differ")
        date, digest = pool_identity(self.ensure_current_snapshot())
        if (date, digest) != (source_pool_date, source_pool_codes_hash):
            raise ValueError("Watch/Pool source identity mismatch")
        target = WATCH_MIDWEEK if self._midweek else WATCH_COMPLETE
        if Path(target_path).resolve() != (Path(DATA_ROOT) / target).resolve():
            raise ValueError("invalid Watch companion target")
        if self._watch_companion is not None:
            raise ValueError("duplicate companion")
        source = Path(staged_path)
        if not source.is_file() or source.suffix != ".pending":
            raise ValueError("missing staged companion")
        # Validate the *same* schema, phases and event JSON that readers use.
        # Column-only validation could publish a pair that no downloader or
        # dashboard could subsequently parse, despite matching Pool identity.
        # The authority owns manual fields. Merge them once, BEFORE binding
        # the existing staged-file digest; the Watch engine remains unaware.
        published, version, _, _ = published_watch_state(DATA_ROOT)
        if baseline_pair_sha is not None and baseline_pair_sha != version:
            raise RuntimeError("published Complete pair changed before registration")
        draft = read_watch_frame(source)
        if self._midweek:
            # Provisional projection never publishes a manual control value.
            draft["download_hold_reason"] = ""
        else:
            draft = inherit_download_holds(draft, [] if rebaseline else published)
        draft.to_csv(source, index=False, encoding="utf-8-sig")
        rows = parse_watch_csv(source)
        if (Path(DATA_ROOT) / ".git").exists() and version is not None and (
                rebaseline or published_watch_record(DATA_ROOT)["bf_version"] != bf_version):
            context = resolve_exit_watch_context(DATA_ROOT, snapshot_date=date, midweek=self._midweek,
                                                bf_version=bf_version, rebaseline_authorized=rebaseline)
            if (context["mode"] == "rebaseline") != rebaseline:
                raise ValueError("BF Watch generation must match context")
            if rebaseline:
                validate_recomputed_baseline(DATA_ROOT, baseline_proof, prior=context["prior_pair"],
                                             pool=self.ensure_current_snapshot(), rows=rows,
                                             bf_version=bf_version)
            elif baseline_proof is not None:
                raise ValueError("unexpected BF cutover baseline evidence")
        elif rebaseline:
            raise ValueError("BF cutover requires published Git provenance")
        elif baseline_proof is not None:
            raise ValueError("unexpected BF cutover baseline evidence")
        elif version is not None and (Path(DATA_ROOT) / ".git").exists():
            validate_published_cutover(DATA_ROOT, "origin/main")
        if not self._midweek and any(r["phase"] == "PROVISIONAL_OUT" for r in rows):
            raise ValueError("complete Watch cannot contain provisional rows")
        if any(r["snapshot_date"] != date for r in rows):
            raise ValueError("Watch rows reference another Pool")
        self._watch_companion = dict(target=str(target_path), staged=str(staged_path),
                                      date=date, digest=digest, watch_version=version,
                                      bf_version=bf_version, rebaseline=rebaseline,
                                      baseline_proof=baseline_proof,
                                      sha=sha256(source.read_bytes()).hexdigest())

    def register_structure_companion(self, payload: dict) -> None:
        """Bind optional observation facts; no physical writes before commit."""
        if self._published_digest is None or self._structure_companion is not None:
            raise RuntimeError("Structure Watch requires a published run and one companion")
        self._structure_companion = payload

    def _locked_structure_artifacts(self):
        root = Path(DATA_ROOT)
        paths = (STRUCTURE_PATH, STRUCTURE_META_PATH)
        # Path ownership alone is not permission to commit an old dirty file.
        # Check tracked deletions as well as untracked remnants before Watch
        # is replaced. A repo without the feature is left untouched.
        exists = any((root / path).exists() for path in paths)
        if (root / ".git").exists():
            for path in paths:
                tracked = subprocess.check_output(
                    ["git", "-C", DATA_ROOT, "ls-files", "--", path], text=True).strip()
                if (subprocess.run(["git", "-C", DATA_ROOT, "diff", "--quiet", "HEAD", "--", path],
                                   check=False).returncode != 0 or
                        (not tracked and (root / path).exists())):
                    raise RuntimeError("dirty Structure Watch file; recovery required")
        if not exists and self._structure_companion is None:
            return None
        pool_raw = Path(self._snapshot_path).read_bytes()
        if sha256(pool_raw).hexdigest() != self._published_digest:
            raise RuntimeError("BF Pool changed before locked Structure Watch publication")
        source, _ = pool_identity(self.ensure_current_snapshot())
        kind = "midweek" if self._midweek else "complete"
        # An unreadable other-mode Pool does not authorize overwriting the
        # optional view or invalidate this run's otherwise valid Pool.
        try:
            latest = latest_pool_identity(root)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            logging.warning("Cannot identify latest Structure Watch source: %s", type(exc).__name__)
            return None
        if latest != (source, kind) or (previous_structure_date(root) or "") > source:
            logging.warning("Older BF run does not overwrite the latest Structure Watch")
            return None
        if self._structure_companion is None:
            # Compatible old callers must not leave a matching successful view
            # masquerading as a newly computed one.
            payload = {"rejected_count": 0, "excluded_count": 0, "rows": [],
                       "pre_breakout_alert_min_pct": None,
                       "failures": {"RUN": "OBSERVATION_NOT_PROVIDED"}}
        else:
            payload = self._structure_companion
        return build_artifacts(payload, pool_raw, kind=kind,
                               bf_version=self._published_bf_version)

    def commit(self) -> None:
        pool = self.ensure_current_snapshot()
        if self._complete_revision is not None:
            raise RuntimeError("Complete revision requires explicit local finalization")
        target = WATCH_MIDWEEK if self._midweek else WATCH_COMPLETE
        art = self._watch_companion
        if art is None:
            # Deleting the local Watch file does not disable a feature that was
            # already published. Never silently revert to Pool-only commits.
            if ((Path(DATA_ROOT) / target).exists() or
                ((Path(DATA_ROOT) / ".git").exists() and
                 watch_was_ever_published(DATA_ROOT))):
                raise RuntimeError("published Watch exists; BF run requires companion")
            _commit_pool(self.path)
            return
        if pool_identity(pool) != (art["date"], art["digest"]):
            raise RuntimeError("BF Pool changed after companion was attached")
        staged, published = Path(art["staged"]), Path(art["target"])

        def prepare_locked_watch() -> None:
            # Same managed publisher lock as manual Watch-only edits. Never
            # overwrite the official file before validating its Git vintage.
            if art["watch_version"] is not None:
                _, current_version, _, _ = published_watch_state(DATA_ROOT)
                if current_version != art["watch_version"]:
                    raise RuntimeError(
                        "published complete Watch changed since preparation; "
                        "discard this run and rerun after checking external side effects"
                    )
            _assert_bf_version(art["bf_version"])
            if not staged.is_file():
                raise RuntimeError("staged Watch missing")
            if sha256(staged.read_bytes()).hexdigest() != art["sha"]:
                raise RuntimeError("staged Watch mutated")
            if art["rebaseline"] and (Path(DATA_ROOT) / ".git").exists():
                context = resolve_exit_watch_context(DATA_ROOT, snapshot_date=art["date"], midweek=False,
                    bf_version=art["bf_version"], rebaseline_authorized=True)
                validate_recomputed_baseline(DATA_ROOT, art["baseline_proof"],
                    prior=context["prior_pair"], pool=self.ensure_current_snapshot(),
                    rows=parse_watch_csv(staged), bf_version=art["bf_version"])
                prior = published_watch_record(DATA_ROOT)
                if prior["bf_version"] != art["bf_version"]:
                    # A Watch-only commit must inherit its underlying Pool version.
                    # An actual new-generation Complete Pool change is therefore
                    # required, rather than publishing an unreadable Watch-only cutover.
                    changed_pool = subprocess.run(
                        ["git", "-C", DATA_ROOT, "diff", "--quiet", "HEAD", "--",
                         "us/breakout_follow_pool.csv"], check=False).returncode
                    if changed_pool != 1:
                        raise RuntimeError("BF cutover requires a Complete Pool change")
            os.replace(staged, published)
            if art["rebaseline"]:
                midweek = Path(DATA_ROOT) / WATCH_MIDWEEK
                fd, temp_path = tempfile.mkstemp(prefix=".bf-rebaseline.", suffix=".pending",
                                                 dir=str(midweek.parent))
                try:
                    with os.fdopen(fd, "wb") as handle:
                        watch_frame([], snapshot_date=art["date"], pool_codes_hash=art["digest"]).to_csv(
                            handle, index=False, encoding="utf-8-sig")
                    os.replace(temp_path, midweek)
                finally:
                    if os.path.exists(temp_path):
                        os.unlink(temp_path)
            if not published.is_file() or sha256(published.read_bytes()).hexdigest() != art["sha"]:
                raise RuntimeError("Watch companion missing or corrupt")

        extra_paths = [str(published)]
        if art["rebaseline"]:
            extra_paths.append(str(Path(DATA_ROOT) / WATCH_MIDWEEK))
        structure_paths = [str(Path(DATA_ROOT) / path)
                           for path in (STRUCTURE_PATH, STRUCTURE_META_PATH)]
        # Both modes own the same latest-only paths. Keep ownership even if
        # observation failed or was skipped to allow a valid pending ancestor.
        extra_paths.extend(structure_paths)

        def prepare_locked_companions():
            artifacts = self._locked_structure_artifacts()
            prepare_locked_watch()
            if artifacts is not None:
                replace_artifacts(DATA_ROOT, *artifacts)

        _commit_pool(self.path, extra_paths=extra_paths,
                     before_stage=prepare_locked_companions, bf_version=art["bf_version"],
                     **({"baseline_proof": art["baseline_proof"]} if art["baseline_proof"] is not None else {}))
        if art["rebaseline"] and (Path(DATA_ROOT) / ".git").exists():
            pair = published_watch_record(DATA_ROOT)
            if pair["bf_version"] != art["bf_version"] or (
                pair["source"], pair["digest"]) != (art["date"], art["digest"]):
                raise RuntimeError("published BF rebaseline pair verification failed")
            validate_published_cutover(DATA_ROOT, "origin/main")
        self._watch_companion = None
        self._structure_companion = None

    def commit_complete_revision(self, finalize_revision) -> None:
        """Publish and finish the caller's local revision under the managed lock."""
        if not callable(finalize_revision):
            raise TypeError("Complete revision requires a local finalization callback")
        if (self._complete_revision is None or self._revision_workspace is None
                or self._structure_companion is None):
            raise RuntimeError("Complete revision requires a staged Pool and Structure Watch")
        revision = self._complete_revision
        root = Path(DATA_ROOT)
        complete_pool = Path(self.path)

        def prepare_locked_revision() -> None:
            pool = self.ensure_current_snapshot()
            validate_complete_revision(root, pool, bf_version=self._published_bf_version,
                                       baseline_pair_sha=revision["pair_sha"])
            baseline = revision["pair_sha"]
            # Match Git bytes directly, including the CSV encoding and line endings.
            for path in (complete_pool.relative_to(root).as_posix(), WATCH_COMPLETE):
                official = subprocess.check_output(["git", "show", f"{baseline}:{path}"], cwd=root)
                if ((root / path).read_bytes() != official or subprocess.run(
                    ["git", "diff", "--cached", "--quiet", baseline, "--", path],
                    cwd=root, check=False,
                ).returncode != 0):
                    raise RuntimeError(f"Complete revision refuses a dirty published file: {path}")
            artifacts = self._locked_structure_artifacts()
            os.replace(self._snapshot_path, self.path)
            if artifacts is not None:
                replace_artifacts(root, *artifacts)

        # The old official Pool supplies the same date/member trailers as the revision.
        _commit_pool(
            self.path, extra_paths=[str(root / path) for path in
                                    (WATCH_COMPLETE, STRUCTURE_PATH, STRUCTURE_META_PATH)],
            before_stage=prepare_locked_revision, bf_version=self._published_bf_version,
            finalize_revision=finalize_revision,
        )
        self.discard_complete_revision()
        self._complete_revision = None
        self._structure_companion = None


def _complete_revision_pending(root: Path) -> bool:
    if not (root / ".git").exists():
        return False
    result = subprocess.run(["git", "show-ref", "--verify", "--quiet",
                             _COMPLETE_REVISION_PENDING_REF], cwd=root, check=False)
    if result.returncode not in (0, 1):
        result.check_returncode()
    return result.returncode == 0


def assert_no_complete_revision_pending() -> None:
    """Block ordinary BF writers before local mutation during revision recovery."""
    if _complete_revision_pending(Path(DATA_ROOT)):
        raise RuntimeError("Complete revision recovery pending; rerun the explicit revision first")


def _assert_bf_version(bf_version: str) -> None:
    target = bf_version_tuple(bf_version)
    if (Path(DATA_ROOT) / ".git").exists() and watch_was_ever_published(DATA_ROOT):
        current = published_watch_record(DATA_ROOT)["bf_version"]
        if target < bf_version_tuple(current):
            raise RuntimeError("BF publication version rollback refused")


def _pit_store_path() -> str:
    path = SignalEPSLookup.DEFAULT_CSV_PATH
    return path if os.path.isabs(path) else os.path.join(DATA_ROOT, path)


def _commit_managed_csv(paths: str | list[str], *, message: str,
                        before_stage=None, finalize_revision=None) -> None:
    """Publish only owned paths under a per-checkout lock, fail closed on drift.

    A Git commit cannot be pushed in isolation: push includes all its ancestors.
    Check every unpushed commit, not just the final diff, to prevent a foreign
    committed file from hitchhiking with a Pool/Watch publication.
    """
    import fcntl

    root = Path(DATA_ROOT).resolve()
    requested = [paths] if isinstance(paths, str) else list(paths)
    owned = set()
    for raw in requested:
        absolute = Path(raw).resolve()
        if not absolute.is_relative_to(root):
            raise ValueError(f"managed Git path outside data repository: {raw}")
        owned.add(absolute.relative_to(root).as_posix())
    if not owned:
        raise ValueError("no managed Git files supplied")

    def git(*args, check=True, capture_output=False):
        return subprocess.run(
            ["git", *args], cwd=root, check=check, text=True,
            capture_output=capture_output,
        )

    def output(*args):
        return git(*args, capture_output=True).stdout.strip()

    def is_owned(path: str) -> bool:
        return any(path == item or path.startswith(item.rstrip("/") + "/")
                   for item in owned)

    def assert_outgoing_owned(revision_commit: str | None = None) -> None:
        # A pending legacy Pool-only commit can otherwise hitchhike as an
        # owned ancestor of a new Pool+Watch commit. Path ownership alone does
        # not prove the required paired historical publication invariant.
        requires_pairs = (WATCH_COMPLETE in owned and
                          "us/breakout_follow_pool.csv" in owned and
                          watch_was_ever_published(root))
        commits = output("log", "--format=%H", "origin/main..HEAD").splitlines()
        for commit_sha in commits:
            message_body = output("show", "-s", "--format=%B", commit_sha)
            if commit_sha != revision_commit and any(
                line.startswith("BF-Complete-Revision:") for line in message_body.splitlines()
            ):
                raise RuntimeError("managed publication refuses an unpushed Complete revision")
            parents = output("show", "-s", "--format=%P", commit_sha).split()
            if len(parents) != 1:
                raise RuntimeError("managed publication refuses unpushed merge commits")
            changed = output("diff-tree", "--no-commit-id", "--name-only", "-r",
                             commit_sha).splitlines()
            foreign = [p for p in changed if not is_owned(p)]
            if foreign:
                raise RuntimeError(
                    f"managed publication cannot push foreign committed files: {foreign[:8]}"
                )
            if requires_pairs and "us/breakout_follow_pool.csv" in changed:
                import io
                snapshot_bytes = subprocess.check_output(
                    ["git", "show", f"{commit_sha}:us/breakout_follow_pool.csv"],
                    cwd=root)
                source_date, codes_digest = pool_identity(
                    pd.read_csv(io.BytesIO(snapshot_bytes), dtype={"code": str}, keep_default_na=False, na_values=[""]))
                _assert_bf_version(commit_bf_version(message_body))
                if (f"Watch-Source-Date: {source_date}" not in message_body or
                    f"Watch-Codes-SHA256: {codes_digest}" not in message_body):
                    raise RuntimeError(
                        "managed publication refuses unpaired historical Pool ancestor"
                    )
                validate_published_cutover(root, commit_sha)

    revision_ref = _COMPLETE_REVISION_PENDING_REF

    def revision_paths_clean() -> bool:
        return not output("status", "--porcelain", "--untracked-files=all",
                          "--ignored=matching", "--", *sorted(owned))

    def revision_head_matches(head: str, base: str) -> bool:
        return head == base or (
            output("show", "-s", "--format=%P", head) == base and
            f"BF-Complete-Revision: {base}" in output("show", "-s", "--format=%B", head).splitlines()
        )

    def restore_revision(base: str) -> None:
        # The revision starts with clean, exact file ownership. Preserve
        # unrelated index and worktree changes when withdrawing its commit.
        head = output("rev-parse", "HEAD")
        if not revision_head_matches(head, base):
            raise RuntimeError("Complete revision cannot withdraw a different local commit")
        if head != base:
            git("reset", "--soft", base)
        tracked = [path for path in sorted(owned) if output("ls-files", "--", path)]
        if tracked:
            git("restore", f"--source={base}", "--staged", "--worktree", "--", *tracked)
        for path in owned.difference(tracked):
            (root / path).unlink(missing_ok=True)

    def revision_is_remote(commit: str) -> bool:
        result = git("merge-base", "--is-ancestor", commit, "origin/main", check=False)
        if result.returncode not in (0, 1):
            result.check_returncode()
        return result.returncode == 0

    def publish_under_lock() -> None:
        recovering = _complete_revision_pending(root)
        if recovering and finalize_revision is None:
            raise RuntimeError("Complete revision recovery pending; rerun the explicit revision first")
        git("fetch", "--no-tags", "origin", "main")
        base = output("rev-parse", "HEAD")
        remote = output("rev-parse", "origin/main")
        if recovering:
            anchor = output("rev-parse", revision_ref)
            if not revision_paths_clean() or not revision_head_matches(base, anchor):
                raise RuntimeError("Complete revision recovery has local changes; inspect before retrying")
            if not revision_is_remote(base):
                restore_revision(anchor)
                git("update-ref", "-d", revision_ref)
                raise RuntimeError("Unpublished Complete revision withdrawn; sync and retry the explicit revision")

        git("merge-base", "--is-ancestor", "origin/main", "HEAD")
        assert_outgoing_owned()
        if finalize_revision is not None:
            if base != remote or not revision_paths_clean():
                raise RuntimeError("Complete revision requires a synced checkout and clean publication files")
            if not recovering:
                git("update-ref", revision_ref, base)
        candidate = base
        push_started = False
        try:
            candidate = stage_commit(base, recovering)
            assert_outgoing_owned(candidate if finalize_revision is not None else None)
            if candidate != remote:
                push_started = True
                git("push", "origin", "HEAD:main")
        except Exception as error:
            if finalize_revision is None:
                raise
            if push_started:
                try:
                    git("fetch", "--no-tags", "origin", "main")
                    accepted = revision_is_remote(candidate)
                except (OSError, subprocess.CalledProcessError) as probe_error:
                    raise RuntimeError(
                        "Complete revision push outcome unknown; managed publication is blocked pending recovery"
                    ) from probe_error
                if accepted:
                    logging.warning("Complete revision push reported failure but the remote accepted %s", candidate)
                else:
                    restore_revision(base)
                    git("update-ref", "-d", revision_ref)
                    raise RuntimeError("Complete revision push failed; unpublished revision withdrawn") from error
            else:
                restore_revision(base)
                if not recovering:
                    git("update-ref", "-d", revision_ref)
                raise

        if finalize_revision is not None:
            try:
                finalize_revision()
            except Exception as exc:
                raise RuntimeError(
                    "Remote Complete revision is published; local finalization failed. "
                    "Rerun the same explicit revision before other publication"
                ) from exc
            git("update-ref", "-d", revision_ref)
        if candidate != remote:
            logging.info("Yfinance_data managed publication completed: %s", ", ".join(sorted(owned)))

    def stage_commit(base: str, recovering: bool) -> str:
        commit_message = message
        if before_stage is not None:
            prepared_message = before_stage()
            if prepared_message is not None:
                commit_message = prepared_message

        protected = ("us/breakout_follow_pool.csv",
                     "us/breakout_follow_pool_midweek.csv", WATCH_COMPLETE, WATCH_MIDWEEK)
        if not any(is_owned(p) for p in protected):
            clean = git("diff", "--quiet", "HEAD", "--", *protected, check=False)
            if clean.returncode != 0:
                raise RuntimeError("another writer left dirty Pool/Watch files")
        pending = output("ls-files", "--", "us/*.pending", "us/.*.pending").splitlines()
        if pending:
            raise RuntimeError(f"tracked Watch pending files: {pending[:8]}")

        staged_paths = [path for path in sorted(owned)
                        if (root / path).exists() or output("ls-files", "--", path)]
        if staged_paths:
            git("add", "-A", "--", *staged_paths)
            staged = git("diff", "--cached", "--quiet", "--", *staged_paths, check=False)
            if staged.returncode not in (0, 1):
                staged.check_returncode()
            if staged.returncode == 1:
                if recovering:
                    raise RuntimeError("Complete revision recovery must reproduce the published files exactly")
                if finalize_revision is not None:
                    commit_message += f"\nBF-Complete-Revision: {base}"
                git("commit", "--only", "-m", commit_message, "--", *staged_paths)
        return output("rev-parse", "HEAD")

    git_path = output("rev-parse", "--git-path", "bf-pool-watch-publish.lock")
    lock_path = Path(git_path)
    if not lock_path.is_absolute():
        lock_path = root / lock_path
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+") as lock_handle:
        fcntl.flock(lock_handle, fcntl.LOCK_EX)
        try:
            publish_under_lock()
        finally:
            fcntl.flock(lock_handle, fcntl.LOCK_UN)


def _commit_pool(pool_path: str, *, extra_paths: list[str] | None = None,
                 before_stage=None, bf_version: str = "0.0.1", finalize_revision=None,
                 baseline_proof=None) -> None:
    """Commit only a pool that satisfies the current EPS publication contract."""
    if os.path.exists(pool_path):
        pool = pd.read_csv(pool_path, dtype={"code": str}, keep_default_na=False, na_values=[""], encoding="utf-8-sig")
        _validate_eps_publication_contract(pool)

    managed_paths = [pool_path, *(extra_paths or [])]
    pit_path = _pit_store_path()
    if finalize_revision is None and os.path.exists(pit_path):
        managed_paths.append(pit_path)

    message = "Update breakout follow pool"
    if extra_paths:
        source, digest = pool_identity(pool)
        message += f"\n\nWatch-Source-Date: {source}\nWatch-Codes-SHA256: {digest}\nWatch-BF-Version: {bf_version}"
    if baseline_proof is not None:
        message += "\n" + recomputed_baseline_trailer(baseline_proof)
    if finalize_revision is not None:
        _commit_managed_csv(managed_paths, message=message, before_stage=before_stage,
                            finalize_revision=finalize_revision)
    elif before_stage is None:
        _commit_managed_csv(managed_paths, message=message)
    else:
        _commit_managed_csv(managed_paths, message=message,
                            before_stage=before_stage)


def get_download_hold(code: str) -> dict:
    """Query the current published COMPLETE Watch identity and manual reason."""
    published, _, _, _ = published_watch_state(DATA_ROOT)
    row = next((r for r in published if r["code"] == code), None)
    if row is None:
        raise ValueError(f"no official Watch record for {code}")
    return {key: row.get(key, "") for key in (
        "code", "watch_cycle_id", "phase", "download_hold_reason")}


def set_download_hold(code: str, watch_cycle_id: str, reason: str) -> None:
    """Set or clear exactly one manual field in the published active Cycle."""
    from pool_exit_watch_store import ACTIVE_PHASES
    if not code or not watch_cycle_id or not isinstance(reason, str):
        raise ValueError("code, expected watch_cycle_id and string reason are required")
    if len(reason) > 160 or reason != reason.strip() or any(ord(c) < 32 for c in reason):
        raise ValueError("invalid hold reason")
    root = Path(DATA_ROOT)
    target = root / WATCH_COMPLETE

    def prepare_locked_update() -> str:
        # Must use paired authority and verify that local Pool/Watch still
        # exactly match the published version. Never modify dirty snapshots.
        active_watch_codes(root, required=True)
        pair = published_watch_record(root)
        official, source, digest = pair["rows"], pair["source"], pair["digest"]
        bf_version = pair["bf_version"]
        frame = read_watch_frame(target)
        parse_watch_csv(target)
        matched = [i for i, row in frame.iterrows() if
                   row["code"] == code and row["watch_cycle_id"] == watch_cycle_id]
        if len(matched) != 1:
            raise ValueError("official Watch Cycle identity is absent or stale")
        idx = matched[0]
        if frame.at[idx, "phase"] not in ACTIVE_PHASES:
            raise ValueError("only an active official Watch Cycle may be held")
        if not any(r["code"] == code and r["watch_cycle_id"] == watch_cycle_id
                   and r["phase"] in ACTIVE_PHASES for r in official):
            raise ValueError("official Watch Cycle identity changed")
        if frame.at[idx, "download_hold_reason"] == reason:
            return (f"Update BF Watch download hold for {code}\n\n"
                    f"Watch-Source-Date: {source}\nWatch-Codes-SHA256: {digest}\nWatch-BF-Version: {bf_version}")
        frame.at[idx, "download_hold_reason"] = reason
        from pool_exit_watch_store import parse_watch_frame
        parse_watch_frame(frame)
        fd, temp_path = tempfile.mkstemp(prefix=".watch-hold.", suffix=".pending",
                                          dir=str(target.parent))
        os.close(fd)
        try:
            frame.to_csv(temp_path, index=False, encoding="utf-8-sig")
            os.replace(temp_path, target)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
        return (f"Update BF Watch download hold for {code}\n\n"
                f"Watch-Source-Date: {source}\nWatch-Codes-SHA256: {digest}\nWatch-BF-Version: {bf_version}")

    # Watch-only owner: never call _commit_pool, which also owns Pool/EPS PIT.
    _commit_managed_csv([str(target)], message="Update BF Watch download hold",
                        before_stage=prepare_locked_update)


__all__ = [
    "BREAKOUT_FOLLOW_POOL_MIDWEEK_PATH",
    "BREAKOUT_FOLLOW_POOL_PATH",
    "IBD_DOUBLE_BOTTOM_SNAPSHOT_MIDWEEK_PATH",
    "IBD_DOUBLE_BOTTOM_SNAPSHOT_PATH",
    "BreakoutFollowPoolKind",
    "BreakoutFollowPoolRun",
    "IbdDoubleBottomSnapshotRun",
    "classify_breakout_follow_pool",
    "commit_bf_version",
    "complete_snapshot_week",
    "complete_target_week",
    "is_valid_complete_baseline",
    "get_signal_eps",
    "load_industry_lookup",
    "monday_of_week",
    "supplement_latest_pool_signal_eps",
]


def bootstrap_bf_exit_watch(rows: list[dict], recent: dict) -> None:
    """Explicit first publication before next data download."""
    root = Path(DATA_ROOT)
    target = root / WATCH_COMPLETE
    if target.exists() or watch_was_ever_published(root):
        raise RuntimeError("Watch already enabled or needs recovery")
    latest = published_complete_pools(root, limit=2)
    if len(latest) != 2 or latest[0]["ref"] != recent["ref"]:
        raise RuntimeError("bootstrap Pool refs changed")
    when, digest = pool_identity(pd.DataFrame(recent["rows"]))
    official_when, official_digest = pool_identity(pd.DataFrame(latest[0]["rows"]))
    if (when, digest) != (official_when, official_digest):
        raise RuntimeError("bootstrap Pool identity differs from official history")
    # The first Watch has no carried cycles. Its members must be exactly the
    # prior-complete Pool exits, including all former signal=False members.
    old_codes = {str(r["code"]) for r in latest[1]["rows"]}
    recent_codes = {str(r["code"]) for r in latest[0]["rows"]}
    expected = old_codes - recent_codes
    if {str(row.get("code")) for row in rows} != expected:
        raise ValueError("bootstrap Watch members differ from complete Pool exit diff")
    frame = watch_frame(rows, snapshot_date=when, pool_codes_hash=digest)
    fd, pending = tempfile.mkstemp(prefix=".bf_pool_exit_watch.",
                                   suffix=".pending", dir=str(target.parent))
    os.close(fd)
    try:
        frame.to_csv(pending, index=False, encoding="utf-8-sig")
        # Bootstrap bypasses register_companion: apply the exact same official
        # row/event contract *before* any local or remote publication.
        validated_rows = parse_watch_csv(pending)
        if any(r["phase"] == "PROVISIONAL_OUT" for r in validated_rows):
            raise ValueError("bootstrap cannot publish provisional Watch rows")
        os.replace(pending, target)
        _commit_managed_csv(
            [str(target)],
            message=(f"Initialize BF Pool Exit Watch\n\nWatch-Source-Date: {when}"
                     f"\nWatch-Codes-SHA256: {digest}"),
        )
    finally:
        if os.path.exists(pending):
            os.unlink(pending)
