# BF Pool Exit Watch V1 — download hold extension

Official complete Watch is the sole authority for download hold decisions. Watch only
adds codes when an official Cycle is AWAITING_DATA or OBSERVING. The final 1D/1W
provider list subtracts all codes with nonempty download_hold_reason, even when
other universe sources or a Stage2 fallback independently include that code.

The published CSV is exactly 24 columns. Its four deleted columns are
source_pool_date, source_pool_codes_hash, breakout_evidence and exit_count.
The added column is download_hold_reason. Both tracked bootstrap CSVs are
migrated once; **old 27-column CSV is intentionally unsupported**. Historical Git
objects are not rewritten. The Pool/Watch pair still uses the existing
Watch-Source-Date and Watch-Codes-SHA256 trailers on each authoritative Watch
commit (including Watch-only manual edits).

Manual CLI: \`python scripts/watch_download_hold.py --code ABC --query\`, then
\`--code ABC --cycle-id ABC:2026-10-26 --hold REQUEST_ERROR\` or \`--resume\`.
Only an existing official active Cycle can be modified. Neither the engine
nor the midweek projection edits manual holds.

At complete Watch companion registration, the data authority reads the latest
published paired Git Watch and merges only the hold field for matching active
code/cycle identities (empty restore values override stale draft values). It
records the published Watch file version alongside the existing staged digest.
At commit, under the existing managed Git lock, the remote is refreshed and
the Watch version is compared **before os.replace**. Changed versions fail with
an explicit rerun requirement. No automatic rebase, merge or repair.

### Revision of a published Complete snapshot

The explicit Complete revision entry point binds a staged Pool to the latest
published Complete pair. The actual snapshot date, BF version, exact Pool
membership and member digest must all match. This path preserves the published
Exit Watch CSV bytes, including every Cycle, frozen anchor, event and manual
hold. The weekly Diff and rebaseline paths keep their existing rules.
Continuing signals retain their published EPS facts. Newly promoted signals
require same-date PIT evidence. The revision does not refresh online EPS.

The same managed Git publisher fetches the remote under its existing lock and
rechecks the captured pair SHA before replacing the staged Pool. A changed pair,
invalid publication or dirty local pair refuses the revision. The Pool commit
retains the pair trailers and includes the applicable Structure Watch and Meta
generated from the final staged Pool bytes.

The revision owns no EPS PIT writes. Before replacing files the publisher
anchors the revision at the current local HEAD under `refs/bf/complete-revision-pending`.
The shared publisher rejects other managed writes while this ref exists, and
rejects an unpushed revision trailer in any ordinary outgoing history.
Ordinary Complete/Midweek Pool writes and EPS supplementation also check this
same ref before writing local files; strategy entry points check it before
scanning or modifying analysis artifacts. Keep production writers paused
throughout revision and recovery.

- A rejection before publication withdraws the attempt. If push reports failure,
  a fresh fetch determines whether the revision is in remote history.
- A confirmed unpublished attempt restores only revision files and HEAD. If the
  remote cannot be reached, the pending ref blocks other managed publication
  until an explicit revision retry can check the remote and withdraw the
  unpublished commit or finish the accepted revision.
- Once the remote contains the revision, keep its commit. If local finalization
  fails, rerun the same explicit revision on the clean, synced original
  checkout with the same inputs. Recovery requires reproducing the published
  files exactly before clearing the pending ref. Divergent or dirty local state
  requires inspection before retrying.

Only manual workflow_dispatch downloads may supply a temporary
\`exclude_tickers\` list to skip an unavailable ticker before its first formal
Watch Cycle. Use this for LXP only if it is still absent from the official
complete Watch. Remove it after the next valid complete Pool diff creates a
real LXP Cycle and then set its manual hold. Never synthesize a Watch Cycle.

### Merge / rollout prerequisite

The CSV migration commit itself must preserve complete Pool trailer identity
so it remains recognizable to official_watch_for_week(). When merging this
PR, use **rebase merge**, preserving that commit's trailers; an ordinary merge
commit or squash commit without these trailers will invalidate latest Watch
pairing. Verify current published Pool identity again before merging. Do not
deploy the strict 24-column reader against an un-migrated 27-column Watch.
