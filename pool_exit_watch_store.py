"""BF Pool Exit Watch published CSV and protected download codes."""
from __future__ import annotations
from pathlib import Path
import json
from datetime import date
import pandas as pd

WATCH_COMPLETE = "us/bf_pool_exit_watch.csv"
WATCH_MIDWEEK = "us/bf_pool_exit_watch_midweek.csv"
ACTIVE_PHASES = frozenset({"AWAITING_DATA", "OBSERVING"})
COLUMNS = (
    "code", "watch_cycle_id", "snapshot_date", "original_pool_date", "original_signal",
    "original_ceiling", "current_ceiling", "anchor_close", "last_verified_price_state",
    "last_price_observed_week",
    "breakout_date", "absence_week", "verified_week", "phase", "current_in_pool",
    "last_exit_reason", "latest_close", "price_state",
    "vs_original_pct", "observed_weeks", "pending_status", "pending_high",
    "events", "download_hold_reason",
)


def parse_watch_frame(frame: pd.DataFrame) -> list[dict]:
    """Validate one identical Watch contract for staged, local and Git blobs."""
    if list(frame.columns) != list(COLUMNS):
        raise ValueError("Watch CSV must use the exact 24-column published schema")
    codes = frame.code.astype(str)
    if (frame.code.isna().any() or codes.eq("").any() or
        codes.str.lower().eq("nan").any() or
        codes.str.strip().ne(codes).any() or codes.duplicated().any()):
        raise ValueError("Watch CSV duplicate/blank/noncanonical code")
    if not frame.phase.isin(
        ("AWAITING_DATA", "OBSERVING", "RETURNED", "PROVISIONAL_OUT", "TREND_ENDED")
    ).all():
        raise ValueError("Watch CSV unknown phase")
    rows = frame.to_dict("records")
    for row in rows:
        # Empty historical fields are legal during initial bootstrap; any
        # populated market date must be canonical before it can be persisted.
        reason = row["download_hold_reason"]
        if not isinstance(reason, str) or len(reason) > 160 or (
            reason and (reason != reason.strip() or
                        any(ord(char) < 32 for char in reason))
        ):
            raise ValueError("Watch CSV invalid download_hold_reason")
        if reason and (row["phase"] not in ACTIVE_PHASES or
                       not str(row.get("watch_cycle_id") or "")):
            raise ValueError("only an active official Watch Cycle can be held")
        for field in ("snapshot_date", "original_pool_date",
                      "absence_week", "verified_week", "last_price_observed_week"):
            value = row.get(field)
            if value is None or value == "":
                continue
            try:
                parsed = date.fromisoformat(str(value))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Watch CSV invalid {field}") from exc
            if (str(value) != parsed.isoformat() or
                (field in {"absence_week", "verified_week",
                           "last_price_observed_week"} and parsed.weekday() != 0)):
                raise ValueError(f"Watch CSV noncanonical {field}")
        value = row["events"]
        events = json.loads(value) if isinstance(value, str) and value else value or []
        if not isinstance(events, list):
            raise ValueError("Watch CSV events must be a JSON array")
        seen = set()
        pullback_lost_count = 0
        for event in events:
            if not isinstance(event, dict) or not all(
                isinstance(event.get(k), str) and event[k]
                for k in ("id", "type", "week")
            ):
                raise ValueError("Watch CSV event is missing its identity")
            try:
                monday = date.fromisoformat(event["week"])
            except ValueError as exc:
                raise ValueError("Watch CSV invalid event market week") from exc
            if (monday.weekday() != 0 or event["week"] != monday.isoformat() or
                event["type"] not in {"POOL_EXIT", "POOL_RETURN", "CEILING_LOST",
                                     "CEILING_RECLAIMED", "ZONE_TOUCH",
                                     "PENDING_CONFIRMED", "PENDING_BLOCKED",
                                     "PULLBACK_LOST", "COVERAGE_GAP", "TREND_ENDED"}):
                raise ValueError("Watch CSV invalid event type or canonical week")
            if event["id"] != f'{event["type"]}:{event["week"]}' or event["id"] in seen:
                raise ValueError("Watch CSV duplicate or mismatched event identity")
            seen.add(event["id"])
            if event["type"] == "PULLBACK_LOST":
                pullback_lost_count += 1
                if pullback_lost_count > 1:
                    raise ValueError("Watch CSV multiple PULLBACK_LOST in one Cycle")
            snapshot_date = row.get("snapshot_date")
            if snapshot_date:
                current_date = date.fromisoformat(str(snapshot_date))
                current_week = current_date.toordinal() - current_date.weekday()
                if monday.toordinal() > current_week:
                    raise ValueError("Watch CSV event references a future market week")
        if row.get("snapshot_date"):
            current_date = date.fromisoformat(str(row["snapshot_date"]))
            current_week = current_date.toordinal() - current_date.weekday()
            for field in ("absence_week", "verified_week", "last_price_observed_week"):
                value = row.get(field)
                if value and date.fromisoformat(str(value)).toordinal() > current_week:
                    raise ValueError(f"Watch CSV {field} references future market week")
            original = row.get("original_pool_date")
            if original and date.fromisoformat(str(original)) > current_date:
                raise ValueError("Watch CSV original_pool_date after snapshot")
        row["events"] = events
    return rows


def read_watch_frame(source) -> pd.DataFrame:
    """Preserve frozen price values across local/Git reads and CSV rewrites."""
    return pd.read_csv(source, dtype={"code": str, "download_hold_reason": str},
                       encoding="utf-8-sig", keep_default_na=False,
                       float_precision="round_trip")


def parse_watch_csv(path: str | Path) -> list[dict]:
    source = Path(path)
    if not source.exists():
        return []
    return parse_watch_frame(read_watch_frame(source))


def _validated_watch_rows(data_root: str | Path = ".", *, required: bool = False) -> list[dict]:
    """Read only the authoritative published complete Pool/Watch pair."""
    import subprocess
    root = Path(data_root)
    source = root / WATCH_COMPLETE
    is_repo = (root / ".git").exists()
    if not source.is_file():
        if is_repo and watch_was_ever_published(root):
            raise RuntimeError("published BF Watch missing; recovery required")
        if required:
            raise RuntimeError("BF Watch must be remotely bootstrapped before market-data download")
        return []
    if is_repo:
        try:
            committed = subprocess.check_output(
                ["git", "-C", str(root), "show", f"origin/main:{WATCH_COMPLETE}"],
                stderr=subprocess.DEVNULL,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError("BF Watch is not confirmed on origin/main") from exc
        if source.read_bytes() != committed:
            raise RuntimeError("local BF Watch differs from published origin/main")
        # A failed BF run may have written a local COMPLETE Pool without ever
        # committing its Watch companion. Never download against that dirty
        # Pool while authenticating the OLD remote Watch by itself.
        pool_path = root / "us/breakout_follow_pool.csv"
        try:
            official_pool = subprocess.check_output(
                ["git", "-C", str(root), "show",
                 "origin/main:us/breakout_follow_pool.csv"],
                stderr=subprocess.DEVNULL,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError("complete BF Pool is not on origin/main") from exc
        if not pool_path.is_file() or pool_path.read_bytes() != official_pool:
            raise RuntimeError("local complete BF Pool differs from published origin/main")
        # Current authority must be the actual HEAD Pool. Historical discovery
        # deliberately skips malformed/older vintages, and therefore cannot
        # decide whether the *current* Pool is safe to use for downloads.
        import io
        from datetime import date
        from bf_snapshot import complete_snapshot_week, monday_of_week
        try:
            head_source, _ = pool_identity(pd.read_csv(
                io.BytesIO(official_pool), dtype={"code": str}, keep_default_na=False))
            complete_snapshot_week(date.fromisoformat(head_source))
        except (ValueError, KeyError, TypeError, pd.errors.ParserError) as exc:
            raise RuntimeError("latest published complete BF Pool invalid") from exc
        head_week = monday_of_week(date.fromisoformat(head_source)).isoformat()
    rows = parse_watch_csv(source)
    if is_repo:
        # The most recent valid historical Pool is NOT necessarily the HEAD
        # Pool: a malformed new revision or a retroactive rollback may
        # otherwise make stale Watch evidence look authoritative.
        latest = published_complete_pools(root, limit=1)
        if (not latest or latest[0]["week"] != head_week or
            latest[0]["snapshot_date"] != head_source):
            raise RuntimeError("latest published complete BF Pool history differs from HEAD")
        official = official_watch_for_week(root, head_week)
        if official is None or rows != official:
            raise RuntimeError("BF Watch is not paired to latest published complete Pool")
    return rows


def active_watch_codes(data_root: str | Path = ".", *, required: bool = False) -> list[str]:
    """All active official Watch codes, including held ones."""
    from market_universe import _normalize_code
    return sorted({code for row in _validated_watch_rows(data_root, required=required)
                   if row["phase"] in ACTIVE_PHASES
                   if (code := _normalize_code(row["code"])) is not None})


def held_watch_codes(data_root: str | Path = ".", *, required: bool = False) -> list[str]:
    """Manual holds in official complete active cycles, normalized for downloads."""
    from market_universe import _normalize_code
    return sorted({code for row in _validated_watch_rows(data_root, required=required)
                   if row["phase"] in ACTIVE_PHASES and row["download_hold_reason"]
                   if (code := _normalize_code(row["code"])) is not None})


def bf_version_tuple(value: str) -> tuple[int, int, int]:
    import re
    if not isinstance(value, str) or not re.fullmatch(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)", value):
        raise ValueError("invalid BF version")
    return tuple(map(int, value.split(".")))


def commit_bf_version(message: str) -> str:
    """Read the BF generation from a Git commit; missing means Legacy."""
    values = [line.split(":", 1)[1].strip() for line in message.splitlines()
              if line.startswith("Watch-BF-Version:")]
    if len(values) > 1:
        raise ValueError("duplicate Watch-BF-Version")
    value = values[0] if values else "0.0.1"
    bf_version_tuple(value)
    return value


def _git(root, *args):
    import subprocess
    return subprocess.check_output(["git", "-C", str(root), *args])


def _pair_paths(midweek=False):
    return ("us/breakout_follow_pool_midweek.csv", WATCH_MIDWEEK) if midweek else (
        "us/breakout_follow_pool.csv", WATCH_COMPLETE)


def _pool_record(root, ref, *, midweek=False):
    import io
    from bf_snapshot import complete_snapshot_week, monday_of_week
    pool_path, _ = _pair_paths(midweek)
    frame = pd.read_csv(io.BytesIO(_git(root, "show", f"{ref}:{pool_path}")),
                        dtype={"code": str}, keep_default_na=False,
                        float_precision="round_trip")
    source, digest = pool_identity(frame)
    if not midweek:
        complete_snapshot_week(date.fromisoformat(source))
    return dict(ref=ref, week=monday_of_week(date.fromisoformat(source)).isoformat(),
                snapshot_date=source, digest=digest, rows=frame.to_dict("records"))


def _pair_refs(root, ref, *, midweek=False):
    return _git(root, "log", ref, "--first-parent", "--format=%H", "--",
                *_pair_paths(midweek)).decode().splitlines()


def _paired_record(root, pool, *, midweek=False):
    import io
    ref, source, digest = pool["ref"], pool["snapshot_date"], pool["digest"]
    message = _git(root, "show", "-s", "--format=%B", ref).decode()
    trailers = message.splitlines()
    if (trailers.count(f"Watch-Source-Date: {source}") != 1 or
        trailers.count(f"Watch-Codes-SHA256: {digest}") != 1):
        raise ValueError("missing Pool/Watch pair trailers")
    version = commit_bf_version(message)
    pool_path, watch_path = _pair_paths(midweek)
    pool_ref = _git(root, "log", "-1", "--first-parent", "--format=%H", ref,
                    "--", pool_path).decode().strip()
    if pool_ref != ref:
        pool_version = commit_bf_version(_git(root, "show", "-s", "--format=%B", pool_ref).decode())
        if version != pool_version:
            raise ValueError("Watch-only version differs from its Pool")
    frame = read_watch_frame(io.BytesIO(_git(root, "show", f"{ref}:{watch_path}")))
    rows = parse_watch_frame(frame)
    if any((not midweek and row["phase"] == "PROVISIONAL_OUT") or
           row["snapshot_date"] != source for row in rows):
        raise ValueError("invalid paired Watch rows")
    return dict(rows=rows, pair_sha=ref, source=source, digest=digest,
                bf_version=version, week=pool["week"])


def published_watch_record(data_root: str | Path = ".", *, ref: str = "origin/main",
                           midweek: bool = False) -> dict:
    """Read a validated Pool/Watch pair from one Git publication, even if Watch bytes did not change."""
    import subprocess
    root = Path(data_root)
    if not (root / ".git").exists():
        source = root / _pair_paths(midweek)[1]
        return dict(rows=parse_watch_csv(source) if source.exists() else [],
                    pair_sha=None, source="", digest="", bf_version="0.0.1", week="")
    try:
        pinned = _git(root, "rev-parse", ref).decode().strip()
        head = _pool_record(root, pinned, midweek=midweek)
        pair_ref = _pair_refs(root, pinned, midweek=midweek)[0]
        pair = _paired_record(root, _pool_record(root, pair_ref, midweek=midweek), midweek=midweek)
        if (head["snapshot_date"], head["digest"]) != (pair["source"], pair["digest"]):
            raise ValueError("latest published Pool/Watch differs from HEAD")
        return pair
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError, IndexError) as exc:
        raise RuntimeError("cannot read paired official Watch from published ref") from exc


def published_watch_state(data_root: str | Path = ".") -> tuple[list[dict], str | None, str, str]:
    """Preserve the legacy tuple; identity includes both Complete files."""
    pair = published_watch_record(data_root)
    return pair["rows"], pair["pair_sha"], pair["source"], pair["digest"]


def validate_complete_revision(data_root, pool, *, bf_version, baseline_pair_sha=None) -> dict:
    """Bind a revision to the latest published Complete pair, with identical membership."""
    root = Path(data_root)
    bf_version_tuple(bf_version)
    if not (root / ".git").exists():
        raise RuntimeError("Complete revision requires a published Git pair")
    pinned = _git(root, "rev-parse", "origin/main").decode().strip()
    pair = published_watch_record(root, ref=pinned)
    if baseline_pair_sha is not None and pair["pair_sha"] != baseline_pair_sha:
        raise RuntimeError("Complete revision pair changed since preparation")
    source, digest = pool_identity(pool)
    if source != pair["source"] or bf_version != pair["bf_version"]:
        raise RuntimeError("Complete revision requires the latest published date and BF version")
    official = _pool_record(root, pinned)
    if digest != pair["digest"] or set(pool["code"]) != {r["code"] for r in official["rows"]}:
        raise RuntimeError("Complete revision requires unchanged Pool membership")
    return pair


def pool_version(root, path, *, ref="HEAD"):
    """Version is owned by the commit that actually changed this Pool."""
    sha = _git(root, "log", "-1", "--first-parent", "--format=%H", ref, "--", path).decode().strip()
    if not sha:
        raise ValueError(f"missing BF Pool history: {path}")
    return commit_bf_version(_git(root, "show", "-s", "--format=%B", sha).decode())


def archive_pkl_paths(root, ref):
    """Select the immutable daily/weekly pair at the archived Pool publication."""
    import re
    paths = _git(root, "ls-tree", "-r", "--name-only", ref, "results_pkl").decode().splitlines()
    daily = [p for p in paths if re.fullmatch(r"results_pkl/stock_data_[0-9]{6}_1d\.pkl", p)]
    weekly = [p for p in paths if re.fullmatch(r"results_pkl/stock_data_[0-9]{6}_1wk\.pkl", p)]
    if len(daily) != 1 or len(weekly) != 1 or daily[0].replace("_1d.pkl", "_1wk.pkl") != weekly[0]:
        raise ValueError("BF cutover requires an unambiguous archived daily/weekly PKL pair")
    return daily[0], weekly[0]


def _prior_complete_pair(root, ref, week):
    for pair_ref in _pair_refs(root, ref):
        pool = _pool_record(root, pair_ref)
        if pool["week"] < week:
            return pool, _paired_record(root, pool)
    raise ValueError("missing previous Complete Pool/Watch pair")


def archived_complete_pool_ref(root, pool_ref, snapshot_date):
    """Find the original archive even if a Complete snapshot was revised later."""
    refs = _git(root, "log", pool_ref, "--first-parent", "--format=%H",
                "--", "us/breakout_follow_pool.csv").decode().splitlines()
    result = None
    for ref in refs:
        if _pool_record(root, ref)["snapshot_date"] != snapshot_date:
            break
        result = ref
    if not result:
        raise ValueError("missing archived Complete Pool publication")
    return result


def _archive_pool_ref(root, prior):
    return archived_complete_pool_ref(root, prior["pair_sha"], prior["source"])


def validate_recomputed_baseline(root, proof, *, prior, pool, rows, bf_version):
    """Validate producer evidence and exact initial Watch membership, not row count."""
    from bf_snapshot import is_valid_complete_baseline
    source, _ = pool_identity(pool)
    if not isinstance(proof, dict) or set(proof) != {"date", "bf_version", "archive_ref", "codes", "codes_sha256"}:
        raise ValueError("BF cutover requires recomputed baseline evidence")
    if (proof["date"] != prior["source"] or proof["bf_version"] != bf_version
            or proof["archive_ref"] != _archive_pool_ref(root, prior)
            or not is_valid_complete_baseline(date.fromisoformat(proof["date"]), date.fromisoformat(source))):
        raise ValueError("BF cutover baseline date/version/archive mismatch")
    archive_pkl_paths(root, proof["archive_ref"])
    codes = proof["codes"]
    if not isinstance(codes, list) or not all(isinstance(code, str) for code in codes):
        raise ValueError("invalid BF cutover baseline codes")
    baseline = pd.DataFrame({"code": codes, "snapshot_date": proof["date"]})
    _, digest = pool_identity(baseline)
    if digest != proof["codes_sha256"]:
        raise ValueError("BF cutover baseline membership hash mismatch")
    if ({row["code"] for row in rows} != set(codes) - set(pool["code"])
            or any(row["original_pool_date"] != proof["date"] for row in rows)):
        raise ValueError("BF cutover Watch does not match recomputed baseline exits")


def recomputed_baseline_trailer(proof):
    return "BF-Recomputed-Baseline: " + json.dumps(proof, separators=(",", ":"), sort_keys=True)


def validate_published_cutover(root, ref="HEAD"):
    """Validate monotonic published generations and the active generation's original cutover."""
    pair = published_watch_record(root, ref=ref)
    # Read only commit metadata for the full first-parent history. No historical
    # CSVs or PKLs need loading until we reach the active generation's first week.
    records = _git(root, "log", ref, "-z", "--first-parent", "--format=%H%x00%B",
                   "--", *_pair_paths()).decode().split("\0")
    history = [(sha, message, bf_version_tuple(commit_bf_version(message)))
               for sha, message in zip(records[::2], records[1::2])]
    if any(new[2] < old[2] for new, old in zip(history, history[1:])):
        raise ValueError("BF Complete generation rollback")
    version = bf_version_tuple(pair["bf_version"])
    generation = []
    for sha, message, historical_version in history:
        if historical_version != version:
            break
        generation.append((sha, message))
    if not generation:
        raise ValueError("missing current BF generation history")
    if len(generation) == len(history):
        return  # Initial generation has no earlier version to compare.

    # The current generation may be many weeks old. Verify its first Complete
    # week's latest published pair, not today's evolved Watch membership.
    first_ref = generation[-1][0]
    first = _pool_record(root, first_ref)
    _, prior = _prior_complete_pair(root, first_ref, first["week"])
    first_week = []
    for sha, message in reversed(generation):
        record = _pool_record(root, sha)
        if record["week"] != first["week"]:
            break
        first_week.append((record, message))
    initial = _paired_record(root, first_week[-1][0])
    for record, message in reversed(first_week):
        if record["digest"] != initial["digest"]:
            continue
        lines = [line.split(": ", 1)[1] for line in message.splitlines()
                 if line.startswith("BF-Recomputed-Baseline: ")]
        if lines:
            if len(lines) != 1:
                raise ValueError("duplicate BF cutover baseline proof")
            validate_recomputed_baseline(root, json.loads(lines[0]), prior=prior,
                                         pool=pd.DataFrame(record["rows"]), rows=initial["rows"],
                                         bf_version=initial["bf_version"])
            return
        # One pre-contract production cutover was already replayed and repaired
        # by isolated run 47634943903. Bind the exception to this immutable Watch.
        if record["ref"] == "5f488120233d741b6a6cd44d89da5714a0ee9423":
            audited = _paired_record(root, record)
            normalize = lambda rows: [{k: v for k, v in row.items() if k != "download_hold_reason"} for row in rows]
            if initial["bf_version"] == audited["bf_version"] and normalize(initial["rows"]) == normalize(audited["rows"]):
                return
    raise ValueError("BF cutover has no verified same-version recomputed baseline")


def resolve_exit_watch_context(data_root, *, snapshot_date: str, midweek: bool,
                               bf_version: str, rebaseline_authorized: bool = False) -> dict:
    """Resolve strict same-generation history or an authorized Complete cutover."""
    import logging
    import subprocess
    from bf_snapshot import complete_snapshot_week, monday_of_week
    root = Path(data_root)
    target = bf_version_tuple(bf_version)
    snapshot = date.fromisoformat(snapshot_date)
    if not midweek:
        complete_snapshot_week(snapshot)
    week = monday_of_week(snapshot).isoformat()
    try:
        pinned = _git(root, "rev-parse", "origin/main").decode().strip()
        latest = published_watch_record(root, ref=pinned)
        if latest["week"] > week:
            raise ValueError("snapshot predates published Complete")
        current = latest if latest["week"] == week else None
        prior_pool = None
        prior = None
        for ref in _pair_refs(root, pinned):
            pool = _pool_record(root, ref)
            if pool["week"] >= week:
                continue
            prior_pool, prior = pool, _paired_record(root, pool)
            break
        if prior is None:
            raise ValueError("missing previous Complete Pool/Watch pair")
        old = bf_version_tuple(prior["bf_version"])
        current_version = bf_version_tuple(current["bf_version"]) if current else None
        mode = None
        if old == target and (current is None or current_version == target):
            if current is None:
                validate_published_cutover(root, pinned)
            mode = "normal"
            if rebaseline_authorized:
                logging.warning("ignoring residual BF Watch rebaseline authorization")
        elif not midweek and old < target:
            if current_version == target and not current["rows"]:
                mode = "rebaseline"
            elif rebaseline_authorized and (current is None or current_version < target):
                mode = "rebaseline"
        if mode is None:
            raise ValueError("BF Watch generation/state mismatch or unauthorized rebaseline")
        return dict(mode=mode, previous_pool=prior_pool["rows"] if mode == "normal" else None,
                    previous_watch=prior["rows"] if mode == "normal" else None,
                    baseline_pair_sha=latest["pair_sha"],
                    prior_pair=prior,
                    archive_ref=_archive_pool_ref(root, prior) if mode == "rebaseline" else None)
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError, IndexError) as exc:
        raise RuntimeError("cannot resolve BF Exit Watch context") from exc


def inherit_download_holds(frame: pd.DataFrame, published: list[dict]) -> pd.DataFrame:
    """Only identical active cycles inherit, including an empty manual restore."""
    previous = {(r["code"], str(r["watch_cycle_id"])): r
                for r in published if r["phase"] in ACTIVE_PHASES}
    output = frame.copy()
    output["download_hold_reason"] = [
        previous.get((str(r["code"]), str(r["watch_cycle_id"])), {})
                .get("download_hold_reason", "")
        if r["phase"] in ACTIVE_PHASES else ""
        for r in output.to_dict("records")
    ]
    return output


def watch_frame(rows: list[dict], *, snapshot_date: str, pool_codes_hash: str) -> pd.DataFrame:
    """Canonical minimal public data; row count may legally be zero."""
    if not snapshot_date or not pool_codes_hash:
        raise ValueError("Watch requires source Pool identity")
    output = []
    for row in rows:
        rendered = {name: row.get(name, "") for name in COLUMNS}
        rendered["snapshot_date"] = snapshot_date
        rendered["events"] = json.dumps(row.get("events") or [], ensure_ascii=False, separators=(",", ":"))
        output.append(rendered)
    frame = pd.DataFrame(output, columns=COLUMNS)
    if not frame.empty and (frame.code.eq("").any() or frame.code.duplicated().any()):
        raise ValueError("invalid Watch rows")
    return frame


def pool_identity(pool: pd.DataFrame) -> tuple[str, str]:
    from hashlib import sha256
    if pool.empty or not {"code", "snapshot_date"}.issubset(pool.columns):
        raise ValueError("Pool needs code and snapshot_date")
    dates = pd.to_datetime(pool["snapshot_date"], errors="coerce")
    if dates.isna().any() or dates.dt.date.nunique() != 1:
        raise ValueError("invalid or mixed Pool snapshot_date")
    codes = sorted(pool.code.astype(str))
    if (pool.code.isna().any() or
        any(not code or code.strip() != code or code.lower() == "nan"
            for code in codes) or len(codes) != len(set(codes))):
        raise ValueError("invalid/duplicate Pool codes")
    return dates.iloc[0].date().isoformat(), sha256("\n".join(codes).encode()).hexdigest()


def published_complete_pools(data_root: str | Path = ".", *, limit: int = 3,
                             ref: str = "origin/main") -> list[dict]:
    """Read latest distinct complete Pool weeks from published Git history."""
    import subprocess
    import io
    from datetime import date
    from bf_snapshot import complete_snapshot_week, monday_of_week
    root = Path(data_root)
    log = subprocess.check_output(["git", "-C", str(root), "log", ref,
                                   "--first-parent", "--format=%H", "--",
                                   "us/breakout_follow_pool.csv"], text=True)
    found = {}
    for ref in log.splitlines():
        try:
            data = subprocess.check_output(["git", "-C", str(root), "show",
                                            f"{ref}:us/breakout_follow_pool.csv"])
            frame = pd.read_csv(io.BytesIO(data), dtype={"code": str}, keep_default_na=False,
                                float_precision="round_trip")
            snapshot, _ = pool_identity(frame)
            complete_snapshot_week(date.fromisoformat(snapshot))
            week = monday_of_week(date.fromisoformat(snapshot)).isoformat()
            found.setdefault(week, dict(ref=ref, week=week, snapshot_date=snapshot,
                                        rows=frame.to_dict("records")))
            if len(found) >= limit:
                break
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError):
            continue
    return sorted(found.values(), key=lambda x: x["week"], reverse=True)[:limit]


def watch_was_ever_published(data_root: str | Path = ".") -> bool:
    import subprocess
    return bool(subprocess.check_output(["git", "-C", str(data_root), "log",
        "origin/main", "--format=%H", "--", WATCH_COMPLETE], text=True).strip())


def official_watch_record_for_week(data_root: str | Path, week: str, *,
                                  ref: str = "origin/main") -> dict | None:
    """Read a historical paired record with its generation."""
    import subprocess
    root = Path(data_root)
    try:
        for sha in _pair_refs(root, ref):
            pool = _pool_record(root, sha)
            if pool["week"] == week:
                return _paired_record(root, pool)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError):
        return None
    return None


def official_watch_for_week(data_root: str | Path, week: str, *,
                            ref: str = "origin/main") -> list[dict] | None:
    """Find the latest published Pool/Watch pair, including unchanged empty CSV."""
    record = official_watch_record_for_week(data_root, week, ref=ref)
    return record["rows"] if record is not None else None
