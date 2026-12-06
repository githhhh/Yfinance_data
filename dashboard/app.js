(() => {
  "use strict";

  const app = document.getElementById("app");
  const WATCH_STAGE = "NEAR_BREAKOUT";
  const ENTRY_STATUS_ORDER = ["ACTIONABLE", "UNCONFIRMED", "BELOW_TRIGGER", "EXTENDED"];
  const REVIEW_STATE_ORDER = [WATCH_STAGE, ...ENTRY_STATUS_ORDER];
  const CHANGE_ORDER = ["ENTERED_BUY_ZONE", "BELOW_BUY_POINT", "BECAME_EXTENDED"];
  const NEW_BUY_POINT_ORDER = ["BUY_ZONE", "BELOW_BUY_POINT", "EXTENDED"];
  const ROUTE_LABELS = {
    All: "All",
    ceiling: "Ceiling",
    ceiling_pullback: "Ceiling Pullback",
    ceiling_reclaim: "Ceiling Reclaim",
    ma10_pullback: "MA10 Pullback",
    ma10_touch_confirm: "MA10 Touch",
    pivot: "Pivot",
    three_weeks_tight: "Three Weeks Tight",
  };
  const SIGNAL_SOURCE_LABELS = {
    ceiling_breakout: "Ceiling",
    pivot: "Pivot",
    three_weeks_tight_breakout: "Three Weeks Tight",
    "10_wk_ema_touch_confirm": "MA10 Touch",
  };

  let data = null;
  let state = null;
  let renderedMobile = null;

  function esc(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#039;");
  }

  function bool(value) {
    if (value === true || value === 1) return true;
    const normalized = String(value ?? "").trim().toLowerCase();
    return ["true", "1", "1.0", "yes", "y", "t"].includes(normalized);
  }

  function num(value) {
    if (value === null || value === undefined || value === "") return null;
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  }

  function fmt(value, kind = "number") {
    const parsed = num(value);
    if (parsed === null) return "n/a";
    if (kind === "pct") return `${parsed >= 0 ? "+" : ""}${parsed.toFixed(2)}%`;
    if (kind === "pct1") return `${parsed >= 0 ? "+" : ""}${parsed.toFixed(1)}%`;
    if (kind === "x") return `${parsed.toFixed(2)}×`;
    if (kind === "x1") return `${parsed.toFixed(1)}×`;
    if (kind === "int") return Number.isInteger(parsed) ? String(parsed) : parsed.toFixed(1);
    return parsed.toFixed(2);
  }

  function text(value, fallback = "n/a") {
    if (value === null || value === undefined) return fallback;
    const out = String(value).trim();
    return out && !["nan", "none", "<na>"].includes(out.toLowerCase()) ? out : fallback;
  }

  function dateText(value) {
    const out = text(value, "");
    if (!out || ["nat", "nan", "none", "<na>", "null"].includes(out.toLowerCase())) return "";
    return /^\d{4}-\d{2}-\d{2}/.test(out) ? out.slice(0, 10) : out;
  }

  function statusLabel(status) {
    return text(status, "N/A").replaceAll("_", " ");
  }

  function statusColor(status) {
    return data?.ui?.status_meta?.[status]?.color || "#f4f5f7";
  }

  function routeLabel(route) {
    return ROUTE_LABELS[route] || text(route, "N/A").replaceAll("_", " ");
  }

  function signalSourceLabel(source) {
    return SIGNAL_SOURCE_LABELS[source] || text(source, "").replaceAll("_", " ");
  }

  function qualityClass(value) {
    const quality = text(value, "").toLowerCase();
    if (quality.includes("powerful")) return "quality-powerful";
    if (quality.includes("strong")) return "quality-strong";
    if (quality.includes("constructive")) return "quality-constructive";
    if (quality.includes("marginal")) return "quality-marginal";
    if (quality.includes("weak")) return "quality-weak";
    return "";
  }

  function defaultPeriodContext(period) {
    return {
      scope: period === "MIDWEEK" && data.meta.midweek_baseline_available &&
        data.meta.review_comparison_basis !== "UNAVAILABLE" ? "CHANGES" : "ALL_SIGNALS",
      change: "ALL",
      newBuyPoint: "ALL",
      status: "ALL",
      route: "All",
      distanceMin: null,
      distanceMax: null,
      entryVolumeMin: null,
      weeklyVolumeMin: null,
      filtersExpanded: false,
    };
  }

  function initialState() {
    const period = data.default_period === "MIDWEEK" && data.meta.midweek_available ? "MIDWEEK" : "WEEKEND";
    const context = defaultPeriodContext(period);
    return {
      period,
      ...context,
      selected: { WEEKEND: null, MIDWEEK: null },
      industrySelected: { WEEKEND: null, MIDWEEK: null },
      view: "STOCK",
      expandedIndustries: new Set(),
      viewScroll: { STOCK: 0, INDUSTRY: 0 },

      periodContexts: { [period]: { ...context } },
    };
  }

  function periodContextSnapshot() {
    return {
      scope: state.scope,
      change: state.change,
      newBuyPoint: state.newBuyPoint,
      status: state.status,
      route: state.route,
      distanceMin: state.distanceMin,
      distanceMax: state.distanceMax,
      entryVolumeMin: state.entryVolumeMin,
      weeklyVolumeMin: state.weeklyVolumeMin,
      filtersExpanded: state.filtersExpanded,
    };
  }

  function savePeriodContext(period = state.period) {
    state.periodContexts[period] = periodContextSnapshot();
  }

  function restorePeriodContext(period) {
    const context = state.periodContexts[period] || defaultPeriodContext(period);
    state.period = period;
    Object.assign(state, context);
    if (period !== "MIDWEEK" || !data.meta.midweek_baseline_available) {
      state.scope = "ALL_SIGNALS";
      state.change = "ALL";
      state.newBuyPoint = "ALL";
    }
  }

  function rowsForPeriod(period = state.period) {
    return period === "MIDWEEK" ? data.views.midweek.rows : data.views.weekend.rows;
  }

  function isSignalActive(row) {
    if (Object.hasOwn(row, "review_watch_active")) return bool(row.review_watch_active);
    return bool(row.signal);
  }

  function isNearBreakout(row) {
    return !isSignalActive(row) && bool(row.bf_watch_active);
  }

  function isActive(row) {
    return isSignalActive(row) || isNearBreakout(row);
  }

  // Evaluate independent buy points before collapsing them to one ticker row.
  function contextSources(row, forced = null) {
    if (isNearBreakout(row)) return forced === "B" ? [] : ["WATCH"];
    if (forced === "B") return bool(row.review_b_active) ? ["B"] : [];
    if (forced === "A") return (bool(row.review_a_active) || !currentHasComparison()) ? ["A"] : [];
    if (state.newBuyPoint !== "ALL") return bool(row.review_b_active) ? ["B"] : [];
    if (state.change !== "ALL") return bool(row.review_a_active) ? ["A"] : [];
    return [...(bool(row.review_a_active) || !currentHasComparison() ? ["A"] : []),
      ...(currentHasComparison() && bool(row.review_b_active) ? ["B"] : [])];
  }
  function reviewNowMode() {
    return currentHasComparison() && state.scope === "CHANGES" &&
      state.change === "ALL" && state.newBuyPoint === "ALL";
  }
  function eligibleSources(row, forced = null) {
    const sources = contextSources(row, forced);
    if (forced || !reviewNowMode() || isNearBreakout(row)) return sources;
    // A single ticker may have two independent references. Review Now and
    // its status/advanced filters must match the reference that actually changed.
    return sources.filter((src) => src === "A" ?
      (bool(row.review_a_has_value_change) || row.review_selected_price_event === "BP CHANGED")
      : src === "B" ? bool(row.review_b_has_value_change) : false);
  }
  function contextStatus(row, src) {
    if (src === "WATCH") return WATCH_STAGE;
    if (src === "B") {
      // Entry confirmation is independent of selected buy-point price.
      if (row.review_b_status === "ACTIONABLE" && !bool(row.review_b_entry_valid)) {
        return "UNCONFIRMED";
      }
      return row.review_b_status;
    }
    return row.ibd_entry_status;
  }
  function contextRule(row, src) {
    return src === "WATCH" ? text(row.bf_watch_type, "pivot") : src === "B" ? row.review_b_rule : row.ibd_candidate_rule;
  }
  function contextDistance(row, src) {
    return src === "WATCH" ? nearBreakoutDistance(row) : src === "B" ? num(row.review_b_pct) : num(row.current_vs_ibd_candidate_pct);
  }
  function contextMatch(row, src, {skipStatus=false, status=null, skipAdvanced=false}={}) {
    const wanted = status || (skipStatus || currentHasComparison() && state.scope === "CHANGES" && state.status === WATCH_STAGE ? "ALL" : state.status);
    if (wanted !== "ALL" && contextStatus(row, src) !== wanted) return false;
    if (skipAdvanced) return true;
    if (state.route !== "All" && contextRule(row, src) !== state.route) return false;
    const pct = contextDistance(row, src);
    if (state.distanceMin !== null && (pct === null || pct < state.distanceMin)) return false;
    if (state.distanceMax !== null && (pct === null || pct > state.distanceMax)) return false;
    if (src !== "WATCH" && state.entryVolumeMin !== null) {
      const v = num(src === "B" ? row.review_b_entry_volume : row.ibd_entry_volume_ratio);
      if (v === null || v < state.entryVolumeMin) return false;
    }
    if (state.weeklyVolumeMin !== null) {
      const v = num(src === "B" ? row.review_b_details?.volume_ratio : row.volume_ratio);
      if (v === null || v < state.weeklyVolumeMin) return false;
    }
    return true;
  }
  function reviewUsesB(row) {
    if (!currentHasComparison() || !bool(row.review_b_active)) return false;
    if (!bool(row.review_a_active) || state.newBuyPoint !== "ALL") return true;
    if (state.change !== "ALL") return false;
    if (state.status !== "ALL" || advancedCount()) {
      if (contextMatch(row,"B") && !contextMatch(row,"A")) return true;
    }
    return state.scope === "CHANGES" && bool(row.review_b_has_value_change) && !bool(row.review_a_has_value_change);
  }

  function reviewOutLabel(row) {
    return bool(row.review_a_active) && row.review_membership === "OUT" && !reviewUsesB(row)
      ? '<small class="pool-out-indicator">OUT</small>'
      : "";
  }

  function statusWithOut(row, statusHtml) {
    const out = reviewOutLabel(row);
    return out ? `<span class="status-stack">${statusHtml}${out}</span>` : statusHtml;
  }

  function reviewFacts(row) {
    if (!reviewUsesB(row)) return row;
    const b = row.review_b_details || {};
    // Missing B structure facts are unavailable, never inherited from A.
    // Stock identity and display metadata may still fall back to the row.
    const fields = [
      "ibd_entry_date", "ibd_entry_close_position", "ibd_entry_breakout_range_ratio",
      "base_depth_pct", "base_duration_weeks", "ceiling", "ceiling_date",
      "breakout_date", "pullback_pct", "pullback_duration_weeks",
      "pullback_peak_date", "pullback_peak_price", "pullback_v_is_dry",
      "eps_yoy_growth", "dist_to_52w_high_pct", "volume_ratio",
    ];
    return { ...row, ...Object.fromEntries(fields.map((field) =>
      [field, Object.hasOwn(b, field) ? b[field] : null]
    )) };
  }

  function displayStatus(row) {
    if (isNearBreakout(row)) return WATCH_STAGE;
    if (reviewUsesB(row)) return contextStatus(row, "B");
    if (bool(row.review_a_active) && row.review_data_available === false) return "NO_DATA";
    return row.ibd_entry_status;
  }

  function reviewSetup(row) {
    return isNearBreakout(row) ? text(row.bf_watch_type, "pivot") : reviewUsesB(row) ? row.review_b_rule : row.ibd_candidate_rule;
  }

  function setupHtml(row) {
    const primary = routeLabel(reviewSetup(row));
    const overridden = isNearBreakout(row) || reviewUsesB(row) ? "" : text(row.overridden_signal_source, "");
    if (!overridden) return esc(primary);
    return `${esc(primary)}<br><small>↳ ${esc(signalSourceLabel(overridden))}</small>`;
  }

  function nearBreakoutTarget(row) {
    const genericTarget = num(row.bf_watch_trigger_price);
    if (genericTarget !== null) return genericTarget;
    const sResistance = num(row.bf_watch_s_resistance);
    return sResistance !== null ? sResistance : num(row.bf_watch_m_resistance);
  }

  function nearBreakoutDistance(row) {
    const genericDistance = num(row.bf_watch_distance_pct);
    if (genericDistance !== null) return genericDistance;
    const sResistance = num(row.bf_watch_s_resistance);
    return sResistance !== null
      ? num(row.bf_watch_s_distance_pct)
      : num(row.bf_watch_m_distance_pct);
  }

  function watchTargetSource(row) {
    const watchType = reviewSetup(row);
    if (watchType === "ceiling_pullback") return "Recovery High";
    if (watchType === "three_weeks_tight") return "TWK High";
    if (watchType === "ma10_pullback") return "Pending High";
    if (num(row.bf_watch_trigger_price) !== null) return "Pivot Resistance";
    return num(row.bf_watch_s_resistance) !== null ? "S Resistance" : "M Resistance";
  }

  function reviewDistance(row) {
    if (isNearBreakout(row)) return nearBreakoutDistance(row);
    return reviewUsesB(row) ? num(row.review_b_pct) : num(row.current_vs_ibd_candidate_pct);
  }

  function reviewReferencePrice(row) {
    if (isNearBreakout(row)) return nearBreakoutTarget(row);
    return reviewUsesB(row) ? num(row.review_b_price) : num(row.ibd_candidate_price);
  }

  function reviewWeeklyVolume(row) {
    return num(reviewUsesB(row) ? row.review_b_details?.volume_ratio : row.volume_ratio);
  }

  function reviewEntryText(row) {
    if (!reviewUsesB(row)) return text(row.ibd_entry_vol_or_reject, "—");
    if (!bool(row.review_b_entry_valid)) {
      return text(row.review_b_entry_reason, "Volume not confirmed");
    }
    const ratio = num(row.review_b_entry_volume);
    return ratio === null ? "n/a" : fmt(ratio, "x");
  }
  // UI-only vocabulary; preserve the raw reject reason in a hover title.
  function briefEntryReason(raw) {
    const exact = {
      daily_volume_not_confirmed: "Vol Unconfirmed",
      resolver_rejected: "Entry Rejected",
      provider_error: "Data Error",
      Volume_not_confirmed: "Vol Unconfirmed",
      "Volume not confirmed": "Vol Unconfirmed",
    };
    if (Object.hasOwn(exact, raw)) return exact[raw];
    return /^[a-z][a-z0-9]*(?:_[a-z0-9]+)+$/.test(raw)
      ? raw.split("_").map((word) => word[0].toUpperCase() + word.slice(1)).join(" ")
      : raw;
  }

  function displayChange(row) {
    const a = text(row.review_a_event, "") || text(row.review_a_week_event, "");
    const b = text(row.review_b_display_event || row.review_b_event, "");
    return reviewUsesB(row) ? b || "NO CHANGE" : a || b || "NO CHANGE";
  }
  function eventTone(event) {
    if (/→ BELOW$/.test(event)) return "danger";
    if (/→ EXT$/.test(event) || /→ EXTENDED$/.test(event)) return "extended";
    if (/→ ZONE$/.test(event) || /→ ACTIONABLE$/.test(event) || event === "NEW BUY POINT" || event === "NEW") return "success";
    return event === "NO DATA" || event === "No Data" ? "warning" : "muted";
  }
  function readableMidweekEvent(raw) {
    if (raw === "NEW BP") return "NEW BUY POINT";
    if (raw === "BP CHANGED") return "BUY POINT CHANGED";
    if (raw === "CURRENT") return "NO CHANGE";
    if (raw === "SNAPSHOT") return "CURRENT SNAPSHOT";
    return raw || "NO DATA";
  }
  // Compact main-table copy is deliberately separate from the complete
  // evidence in the tooltip / mobile expanded details.
  function compactChangeEvent(raw) {
    if (raw === "NEW BP") return "NEW";
    if (raw === "BP CHANGED") return "CHANGED";
    if (raw === "NO DATA") return "No Data";
    if (raw === "CURRENT" || raw === "SNAPSHOT" || raw === "NO CHANGE") return "";
    return raw || "";
  }
  function stillLabel(row, sources) {
    const preferred = reviewUsesB(row) ? "B" : "A";
    const source = sources.includes(preferred) ? preferred : sources[0];
    if (!source) return ["No History", "No comparable buy-point source"];
    if (source === "B") {
      const event = text(row.review_b_display_event || row.review_b_event, "");
      if (event === "SNAPSHOT" || !event) {
        return ["No Prior", "Current Midweek Buy Point · previous comparison unavailable"];
      }
    } else if (row.review_data_available === false) {
      return ["No Data", "Weekend Buy Point · market price unavailable"];
    }
    const status = contextStatus(row, source);
    if (status === "NO_DATA") return ["No Data", "Price or status unavailable"];
    const labels = {
      ACTIONABLE: "Actionable", UNCONFIRMED: "Unconfirmed",
      EXTENDED: "Extended", BELOW_TRIGGER: "Below",
      NEAR_BREAKOUT: "Near Breakout",
    };
    const name = labels[status] || statusLabel(status);
    return [`Still ${name}`, `${source === "B" ? "Midweek" : "Weekend"} Buy Point · no new reportable event · ${statusLabel(status)}`];
  }
  function changeItems(row) {
    const items = [];
    // Change is the reason this filtered row is visible, not a catalogue of
    // unrelated historical differences. Explicit Weekend/Midweek quick groups
    // retain their own cumulative/snapshot semantics.
    const sources = eligibleSources(row).filter((source) => contextMatch(row, source));
    const incremental = reviewNowMode();
    if (bool(row.review_a_active) && sources.includes("A") &&
        (!incremental || bool(row.review_a_has_value_change))) {
      // Explicit What Changed is anchored to the immutable Weekend price.
      // Only Review Now prioritizes the latest published/observed increment.
      const cumulative = state.change !== "ALL";
      const raw = row.review_data_available === false ? "NO DATA" :
        cumulative ? text(row.review_a_week_event, "") :
        text(row.review_a_event, "") || text(row.review_a_week_event, "");
      const basis = !cumulative && row.review_a_event
        ? row.review_a_focus_basis === "WEEKEND" ? "Vs Weekend" :
          row.review_a_focus_basis === "PRIOR_SESSION" ? "Vs Prior Session" : "Vs Previous Snapshot"
        : "Vs Weekend";
      const event = compactChangeEvent(raw);
      // In Review Now, a membership-only change is the new event; an older
      // Vs Weekend difference must not be shown as today's change reason.
      const membershipOnly = incremental && !text(row.review_a_event, "") &&
        !!text(row.review_membership_event, "");
      if (event && !membershipOnly) items.push(["Weekend", "Weekend Buy Point", event, raw, basis]);
      else if (row.review_membership_event) {
        const changedTo = row.review_membership === "OUT" ? "OUT" : "IN";
        items.push(["Weekend", "Weekend Buy Point", "POOL " + changedTo, "Pool " + row.review_membership_event, "Vs Previous Snapshot"]);
      }
    }
    if (bool(row.review_b_active) && sources.includes("B") &&
        (!incremental || bool(row.review_b_has_value_change))) {
      const raw = text(row.review_b_display_event || row.review_b_event, "");
      const basis = row.review_b_display_basis === "PREVIOUS_SNAPSHOT" ? "Vs Previous Snapshot" :
        row.review_b_display_basis === "WEEKEND" ? "Vs Weekend" :
        "Previous Snapshot Unavailable";
      const event = compactChangeEvent(raw);
      if (event) items.push(["Midweek", "Midweek Buy Point", event, readableMidweekEvent(raw), basis]);
    }
    // A fixed Weekend buy point did not move; only today's selected
    // Midweek price changed back from B to A. Keep the two facts separate.
    if (state.change === "ALL" && state.newBuyPoint === "ALL" &&
        row.review_selected_price_event === "BP CHANGED" && sources.includes("A")) {
      items.push(["Selected", "Selected Buy Point", "TO WEEKEND",
        "BP CHANGED · selected price returned to Weekend", "Vs Previous Snapshot"]);
    }
    return {items, sources};
  }
  function changeLines(row) {
    if (isNearBreakout(row)) {
      return '<span class="change-still" title="Near Breakout · watch only; no formal buy-point change">Still Near Breakout</span>';
    }
    const {items, sources} = changeItems(row);
    if (!items.length) {
      const [label, detail] = stillLabel(row, sources);
      return `<span class="change-still" title="${esc(detail)}">${esc(label)}</span>`;
    }
    return '<div class="change-lines">'+items.map(([shortSource, fullSource, event, meaning, basis]) => {
      const context = `${fullSource} · ${meaning} · ${basis}`;
      return `<div class="change-line" title="${esc(context)}" aria-label="${esc(context)}"><span class="change-origin">${esc(shortSource)}</span><span class="change-event ${eventTone(event)}">${esc(event)}</span><small class="change-basis">${esc(basis)}</small></div>`;
    }).join("")+'</div>';
  }

  function currentHasComparison() {
    return state.period === "MIDWEEK" && data.meta.midweek_baseline_available;
  }

  function expectedMarketDate() {
    return state.period === "MIDWEEK"
      ? data.meta.midweek_snapshot_date || null
      : data.meta.complete_snapshot_date || null;
  }

  function rsTitle(row) {
    const meta = data?.meta?.rs_reference || {};
    const source = meta.source || "Fred6725/rs-log";
    const poolDate = expectedMarketDate();
    const sourceDate = meta.market_date || null;
    const current = num(row?.rs_percentile);

    if (current === null) {
      if (!meta.available) {
        return `RS N/A\nSource: ${source}\nPublic reference unavailable.`;
      }
      if (!poolDate || sourceDate !== poolDate) {
        return `RS N/A\nSource: ${source}\nRS market date: ${sourceDate || "N/A"}\nPool market date: ${poolDate || "N/A"}\nExact trading-date match required.`;
      }
      return `RS N/A\nSource: ${source}\nTicker is not present in the current public RS dataset.`;
    }

    return [
      `RS Percentile: ${current}`,
      `1M ago: ${num(row.rs_1m_percentile) ?? "N/A"}`,
      `3M ago: ${num(row.rs_3m_percentile) ?? "N/A"}`,
      `6M ago: ${num(row.rs_6m_percentile) ?? "N/A"}`,
      `Market date: ${sourceDate || "N/A"}`,
      `Source: ${source}`,
      "IBD-style reference; not official IBD RS and not a ranking gate.",
    ].join("\n");
  }

  function filterRows(rows, exclude = "", opts = {}) {
    const cmp = currentHasComparison();
    const newQuick = cmp && state.newBuyPoint !== "ALL" && !["newBuyPoint","bothQuick"].includes(exclude);
    const aQuick = cmp && state.change !== "ALL" && !["change","bothQuick"].includes(exclude);
    return rows.filter((row) => {
      if (!isActive(row)) return false;
      // Quick groups are source-specific collections: Weekend tracks the
      // cumulative fixed buy-point position; Midweek lists the current B
      // snapshot. Neither is limited to today's Review Now increment.
      if (cmp && state.scope === "CHANGES" && !opts.ignoreScope &&
          !newQuick && !aQuick && !bool(row.review_has_value_change)) return false;
      if (aQuick && row.review_weekend_buy_point_change !== state.change) return false;
      if (newQuick && !(bool(row.review_new_buy_point) && row.review_new_buy_point_zone === state.newBuyPoint)) return false;
      const forced = opts.forceSource || (newQuick ? "B" : aQuick ? "A" : null);
      return eligibleSources(row, forced).some((src) => contextMatch(row, src, {
        skipStatus:exclude==="status", skipAdvanced:exclude==="advanced"
      }));
    });
  }
  function filterCounts(rows) {
    const statusBase = filterRows(rows,"status");
    const aBase = filterRows(rows,"bothQuick",{forceSource:"A",ignoreScope:true});
    const bBase = filterRows(rows,"bothQuick",{forceSource:"B",ignoreScope:true});
    const status = Object.fromEntries(REVIEW_STATE_ORDER.map((key)=>[
      key,statusBase.filter((row)=>eligibleSources(row).some((src)=>contextMatch(row,src,{status:key}))).length
    ]));
    if (currentHasComparison() && state.scope==="CHANGES") status[WATCH_STAGE]=rows.filter(isNearBreakout).length;
    return {
      status,
      change:Object.fromEntries(CHANGE_ORDER.map((key)=>[key,aBase.filter((row)=>row.review_weekend_buy_point_change===key).length])),
      newBuyPoint:Object.fromEntries(NEW_BUY_POINT_ORDER.map((key)=>[key,bBase.filter((row)=>
        bool(row.review_new_buy_point)&&row.review_new_buy_point_zone===key).length]))
    };
  }
  function sortRows(rows) {
    const result = [...rows];
    if (currentHasComparison() && state.scope==="CHANGES") {
      const rank = (row) => {
        // Only rank the buy-point event that the user can actually see in
        // the selected quick/status/advanced filter context.
        // Prioritize the *displayed* change, not an older cumulative
        // Weekend transition shadowed by today's membership-only event.
        const items = changeItems(row).items;
        const a = items.find((item) => item[0] === "Weekend")?.[2] || "";
        const b = items.find((item) => item[0] === "Midweek")?.[2] || "";
        if (b && contextStatus(row,"B")==="ACTIONABLE" && b!=="CURRENT") return 0;
        if (/→ ZONE$/.test(a) && row.ibd_entry_status==="ACTIONABLE") return 1;
        if (b && contextStatus(row,"B")==="UNCONFIRMED" && b!=="CURRENT") return 2;
        if (/→ ZONE$/.test(a)) return 3;
        if (items.some((item) => item[2] === "TO WEEKEND")) return 3;
        if (/→ BELOW$/.test(a) || /→ BELOW$/.test(b)) return 4;
        if (/→ EXT$/.test(a) || /→ EXT$/.test(b)) return 5;
        return 6;
      };
      result.sort((a,b)=>rank(a)-rank(b)||String(a.code).localeCompare(String(b.code)));
      return {rows:result,label:"Review Priority"};
    }
    result.sort((a,b)=>String(a.code).localeCompare(String(b.code),undefined,{numeric:true,sensitivity:"base"}));
    return {rows:result,label:"Code"};
  }

  function advancedCount() {
    return [
      state.route !== "All",
      state.distanceMin !== null || state.distanceMax !== null,
      state.entryVolumeMin !== null,
      state.weeklyVolumeMin !== null,
    ].filter(Boolean).length;
  }

  function resetAdvanced() {
    state.route = "All";
    state.distanceMin = null;
    state.distanceMax = null;
    state.entryVolumeMin = null;
    state.weeklyVolumeMin = null;
  }

  function resetPeriodState(period) {
    if (period === state.period) return;
    savePeriodContext();
    restorePeriodContext(period);
  }

  function freshness(snapshot) {
    if (!snapshot) return { status: "UNKNOWN", label: "Unknown", age: null };
    const snap = new Date(`${snapshot}T12:00:00Z`);
    if (Number.isNaN(snap.getTime())) return { status: "UNKNOWN", label: "Unknown", age: null };
    const now = new Date();
    const today = Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate());
    const day = Date.UTC(snap.getUTCFullYear(), snap.getUTCMonth(), snap.getUTCDate());
    const age = Math.max(0, Math.floor((today - day) / 86400000));
    if (age <= 3) return { status: "FRESH", label: "Fresh", age };
    if (age <= 6) return { status: "AGING", label: "Aging", age };
    return { status: "STALE", label: "Stale", age };
  }

  function headerHtml(rows) {
    const isMidweek = state.period === "MIDWEEK";
    const snapshot = isMidweek ? data.meta.midweek_snapshot_date : data.meta.complete_snapshot_date;
    const signalCount = isMidweek ? Number(data.meta.midweek_current_signal_count ?? 0) : rows.filter((row)=>bool(row.signal)).length;
    const trackedCount = isMidweek ? rows.filter((row)=>bool(row.review_a_active)||bool(row.review_b_active)).length : signalCount;
    const nearCount = rows.filter(isNearBreakout).length;
    const inPool = isMidweek ? rows.filter((row) => row.review_membership !== "OUT").length : rows.length;
    const trackedOut = isMidweek ? ` · <b>${rows.filter((row) => row.review_membership === "OUT").length}</b> Tracked OUT` : "";
    const fresh = freshness(snapshot);
    const badge = `<span class="data-badge ${fresh.status.toLowerCase()}">Data ${esc(fresh.label)}</span>`;
    const comparison = data.meta.review_comparison_basis;
    // The fixed Weekend baseline is already displayed below. Only show a
    // separate Review boundary when it differs, or is unavailable.
    const reviewVs = comparison === "MIDWEEK"
      ? ` · Review vs <b>${esc(data.meta.review_comparison_date || "N/A")}</b> Midweek`
      : comparison === "UNAVAILABLE" ? " · Review unavailable" : "";
    const snapshotText = isMidweek
      ? `Snapshot <b>${esc(snapshot || "N/A")}</b> · Midweek · baseline <b>${esc(data.meta.midweek_baseline_available ? data.meta.complete_snapshot_date : "unavailable")}</b>${reviewVs}`
      : `Snapshot <b>${esc(snapshot || "N/A")}</b>${fresh.age === null ? "" : ` · ${fresh.age}d old`}`;
    return `
      <header class="dashboard-header">
        <div>
          <div class="dashboard-title-row"><div class="dashboard-title">Breakout Pool</div>${badge}</div>
          <div class="dashboard-snapshot">${snapshotText} · <b>${inPool}</b> Pool${trackedOut} · <b>${signalCount}</b> Current Signals · <b>${trackedCount}</b> Tracked Stocks · <b>${nearCount}</b> Near Breakout</div>
        </div>
      </header>`;
  }

  function queueHtml(rows, counts) {
    const comparison = currentHasComparison();
    const activeTotal = rows.filter(isActive).length;
    const changeTotal = comparison
      ? rows.filter(isActive).filter((row) => bool(row.review_has_value_change)).length
      : 0;
    const midweekDisabled = !data.meta.midweek_available;
    const scope = comparison
      ? `<div class="scope-block scope-switch"><div class="control-group-label">Scope</div><div class="segmented">
           <button data-action="scope" data-value="CHANGES" aria-pressed="${state.scope === "CHANGES"}" title="Weekend changes and selected Midweek buy-point price changes; stable Midweek points stay available in New Buy Points">Review Now · ${changeTotal}</button>
           <button data-action="scope" data-value="ALL_SIGNALS" aria-pressed="${state.scope === "ALL_SIGNALS"}">All Review · ${activeTotal}</button>
         </div></div>`
      : `<div class="scope-block scope-static-block"><div class="control-group-label">Scope</div><div class="scope-static">All Review · ${activeTotal}</div></div>`;

    return `
      <section class="review-section">
        <div class="queue-heading ${comparison ? "has-scope-switch" : "has-static-scope"}">
          <div class="queue-title"><h2>Review Queue</h2></div>
          <div class="period-block"><div class="control-group-label">Period</div><div class="segmented">
            <button data-action="period" data-value="MIDWEEK" aria-pressed="${state.period === "MIDWEEK"}" ${midweekDisabled ? 'disabled title="Midweek snapshot unavailable"' : ""}>Midweek Review</button>
            <button data-action="period" data-value="WEEKEND" aria-pressed="${state.period === "WEEKEND"}">Weekend Pool</button>
          </div></div>
          ${scope}
        </div>
        ${contextHtml(counts)}
        ${statusCardsHtml(counts.status)}
      </section>`;
  }

  function contextHtml(counts) {
    if (state.period !== "MIDWEEK") {
      if (!data.meta.midweek_available) return "";
      return `<div class="context-panel"><div class="context-note"><strong>Weekend Baseline</strong><span>Complete weekly pool</span><span>Midweek comparison is not applied in this view.</span></div></div>`;
    }
    if (!data.meta.midweek_baseline_available) {
      return `<div class="context-panel"><div class="context-note"><strong>Midweek Snapshot</strong><span>No valid complete-week baseline</span><span>Weekend Buy Point comparison is unavailable.</span></div></div>`;
    }
    const changeButtons = CHANGE_ORDER.map((key) => quickButton(key, counts.change[key], "change")).join("");
    const newBuyPointButtons = NEW_BUY_POINT_ORDER.map((key) => quickButton(key, counts.newBuyPoint[key], "newBuyPoint", `NEW_BP_${key}`)).join("");
    return `
      <div class="context-panel">
        <div class="quick-groups">
          <div><div class="eyebrow">What Changed <span>Weekend Buy Point</span></div><div class="quick-grid">${changeButtons}</div></div>
          <div><div class="eyebrow">New Buy Points <span>Current Snapshot</span></div><div class="quick-grid">${newBuyPointButtons}</div></div>
        </div>
      </div>`;
  }

  function quickButton(key, count, field, metaKey = key) {
    const meta = data.ui.flow_meta[metaKey] || {};
    const selected = state[field] === key;
    return `<button class="quick-button" style="--quick-color:${esc(meta.color || "#1fcdb4")}" data-action="quick" data-field="${field}" data-value="${key}" aria-pressed="${selected}" title="${esc(meta.tooltip || "")}">
      <span class="symbol">${esc(meta.symbol || "•")}</span><span>${esc(meta.label || key)}</span><span class="count">${count ?? 0}</span>
    </button>`;
  }

  function statusCardHtml(key, count, options = {}) {
    const meta = data.ui.status_meta[key] || {};
    const disabled = Boolean(options.disabled);
    const tooltip = options.tooltip || meta.tooltip || "";
    const pressed = options.pressed ?? (state.status === key);
    return `<button class="status-card${disabled ? " is-disabled" : ""}" style="--tone:${esc(meta.color || "#9ca8b7")}" data-action="status" data-value="${key}" aria-pressed="${pressed}" title="${esc(tooltip)}" ${disabled ? 'disabled aria-disabled="true"' : ""}>
      <span class="status-orb"></span><span><span class="status-label">${esc(meta.label || key)}</span><span class="status-subtitle">${esc(meta.subtitle || "")}</span></span><span class="status-count">${count ?? 0}</span>
    </button>`;
  }

  function statusCardsHtml(counts) {
    const watchDisabled = currentHasComparison() && state.scope === "CHANGES";
    const watch = statusCardHtml(WATCH_STAGE, counts[WATCH_STAGE], {
      disabled: watchDisabled,
      pressed: watchDisabled ? false : state.status === WATCH_STAGE,
      tooltip: watchDisabled ? "Current pre-signal candidates. Available in All Review only." : "",
    });
    const entries = ENTRY_STATUS_ORDER.map((key) => statusCardHtml(key, counts[key])).join("");
    return `<div class="review-stage-status">
      <div class="review-flow-group">
        <div class="review-flow-label">Watch Stage <span>pre-signal · current candidates</span></div>
        <div class="status-grid review-watch-grid">${watch}</div>
      </div>
      <div class="review-flow-group">
        <div class="review-flow-label">Entry Status <span>active signals</span></div>
        <div class="status-grid review-entry-grid">${entries}</div>
      </div>
    </div>`;
  }

  function bounds(rows, field, floor, ceiling) {
    // Slider range must cover every possible source that its filter can match,
    // not merely the source currently chosen for the row's status cell.
    // Otherwise an A EXTENDED / B ACTIONABLE ticker can have B values
    // outside the selectable slider bounds.
    const values = rows.flatMap((row) => contextSources(row).map((source) => {
      if (field === "review_distance_pct") return contextDistance(row, source);
      if (field === "ibd_entry_volume_ratio") return source === "WATCH" ? null :
        num(source === "B" ? row.review_b_entry_volume : row.ibd_entry_volume_ratio);
      if (field === "volume_ratio") return num(
        source === "B" ? row.review_b_details?.volume_ratio : row.volume_ratio
      );
      return num(row[field]);
    })).filter((value) => value !== null);
    if (!values.length) return null;
    const low = Math.min(floor, Math.floor(Math.min(...values) * 10) / 10);
    const high = Math.max(ceiling, Math.ceil(Math.max(...values) * 10) / 10);
    return [Number(low.toFixed(1)), Number(high.toFixed(1))];
  }

  function filtersHtml(rows) {
    const active = advancedCount();
    if (!state.filtersExpanded) {
      return `<section class="filters-wrap"><div class="filters-head"><button class="filter-toggle" data-action="toggle-filters">More Filters · ${active ? `${active} active` : "None"}</button>${active ? `<button class="reset-button" data-action="reset-filters">Reset</button>` : ""}</div></section>`;
    }
    const distance = bounds(rows, "review_distance_pct", -5, 5);
    const entry = bounds(rows.filter(isSignalActive), "ibd_entry_volume_ratio", 0, 1);
    const weekly = bounds(rows, "volume_ratio", 0, 1);
    const dMin = state.distanceMin ?? distance?.[0] ?? -5;
    const dMax = state.distanceMax ?? distance?.[1] ?? 5;
    const entryValue = state.entryVolumeMin ?? entry?.[0] ?? 0;
    const weeklyValue = state.weeklyVolumeMin ?? weekly?.[0] ?? 0;
    return `
      <section class="filters-wrap filters-expanded">
        <div class="filters-head"><button class="filter-toggle expanded" data-action="toggle-filters">More Filters · ${active ? `${active} active` : "None"}</button>${active ? `<button class="reset-button" data-action="reset-filters">Reset</button>` : ""}</div>
        <div class="filter-controls">
          <div class="filter-field"><div class="eyebrow">Setup</div><label>Setup type</label><select data-control="route">${data.ui.setup_options.map((value) => `<option value="${esc(value)}" ${state.route === value ? "selected" : ""}>${esc(routeLabel(value))}</option>`).join("")}</select></div>
          ${distance ? `<div class="filter-field"><div class="eyebrow">Price Position</div><label>Vs Reference · Min</label><input data-control="distance-min" data-dynamic-bounds="true" type="range" min="${distance[0]}" max="${distance[1]}" step="0.1" value="${dMin}"><div class="range-values"><small>${fmt(dMin, "pct1")}</small><small>${state.distanceMin === null ? "Any" : "Active"}</small></div><small class="filter-helper">Watch → trigger · Signal → buy point</small></div>
          <div class="filter-field"><div class="eyebrow">Price Position</div><label>Vs Reference · Max</label><input data-control="distance-max" data-dynamic-bounds="true" type="range" min="${distance[0]}" max="${distance[1]}" step="0.1" value="${dMax}"><div class="range-values"><small>${fmt(dMax, "pct1")}</small><small>${state.distanceMax === null ? "Any" : "Active"}</small></div></div>` : ""}
          ${entry ? `<div class="filter-field"><div class="eyebrow">Volume</div><label>${state.entryVolumeMin === null ? "Entry Volume ≥ Any" : `Entry Volume ≥ ${fmt(entryValue, "x1")}`}</label><input data-control="entry-volume" data-dynamic-bounds="true" type="range" min="${entry[0]}" max="${entry[1]}" step="0.1" value="${entryValue}"><div class="range-values"><small>${fmt(entryValue, "x1")}</small><small>${state.entryVolumeMin === null ? "Any" : "Active"}</small></div><small class="filter-helper">Signal stage only · Watch candidates stay visible as N/A</small></div>` : ""}
          ${weekly ? `<div class="filter-field"><div class="eyebrow">Volume</div><label>${state.weeklyVolumeMin === null ? "Weekly Volume ≥ Any" : `Weekly Volume ≥ ${fmt(weeklyValue, "x1")}`}</label><input data-control="weekly-volume" data-dynamic-bounds="true" type="range" min="${weekly[0]}" max="${weekly[1]}" step="0.1" value="${weeklyValue}"><div class="range-values"><small>${fmt(weeklyValue, "x1")}</small><small>${state.weeklyVolumeMin === null ? "Any" : "Active"}</small></div></div>` : ""}
        </div>
      </section>`;
  }


  // Industry RS is display-only. The authoritative Review filters always run first.
  function industryGroups(rows) {
    const provider = window.BFIndustryRS;
    const grouped = new Map();
    for (const row of rows) {
      const industry = provider?.industryForCode(row.code) || "Unclassified";
      if (!grouped.has(industry)) grouped.set(industry, { name: industry, rs: provider?.industryRS(industry) ?? null, rows: [] });
      grouped.get(industry).rows.push(row);
    }
    const rank = (value) => value === null || value === undefined ? -1 : value;
    for (const group of grouped.values()) {
      // Aggregates reflect the exact currently filtered ticker population.
      group.actionable = group.rows.filter((row) => eligibleSources(row).some((source) =>
        contextMatch(row, source) &&
        contextStatus(row, source) === "ACTIONABLE"
      )).length;
      group.changed = group.rows.filter((row) => eligibleSources(row).some((source) =>
        contextMatch(row, source) && (
          source === "A" && (state.change !== "ALL"
            ? row.review_weekend_buy_point_change === state.change
            : bool(row.review_a_has_value_change) ||
              (state.newBuyPoint === "ALL" && row.review_selected_price_event === "BP CHANGED")) ||
          source === "B" && bool(row.review_b_has_value_change)
        )
      )).length;
      group.rows.sort((a, b) => {
        const delta = rank(provider?.stockRS(b.code)) - rank(provider?.stockRS(a.code));
        return delta || String(a.code).localeCompare(String(b.code));
      });
    }
    return [...grouped.values()].sort((a, b) => (
      rank(b.rs) - rank(a.rs) || a.name.localeCompare(b.name)
    ));
  }

  function reviewIndustry(row) {
    if (state?.view === "INDUSTRY") return window.BFIndustryRS?.industryForCode(row.code) || "Unclassified";
    return row.industry;
  }

  function industryStockRows(rows) {
    return industryGroups(rows).flatMap((group) => group.rows);
  }

  function industryHtml(rows) {
    if (!rows.length) return '<div class="industry-list" data-industry-list tabindex="0" aria-label="Industry review results"><div class="no-results">No matching records.</div></div>';
    const provider = window.BFIndustryRS;
    const loading = !provider || provider.status() === "loading";
    if (loading) return '<div class="industry-list" data-industry-list tabindex="0" aria-label="Industry review results"><div class="industry-notice" role="status">Loading rs-log industry reference…</div></div>';
    const groups = industryGroups(rows);
    const changedLabel = currentHasComparison() && state.change !== "ALL" ? "Vs Weekend" : "Changed";
    const message = loading ? "Loading rs-log industry reference…" :
      provider.status() !== "ready" ? "Industry RS unavailable · showing available stock classifications." : "";
    const codeRow = (row) => {
      const code = esc(row.code);
      const rs = provider?.stockRS(row.code);
      const status = displayStatus(row);
      const statusHtml = currentHasComparison() && bool(row.review_a_active) && bool(row.review_b_active)
        ? `<div class="bp-status-lines"><div class="bp-status-line ${reviewUsesB(row) ? "" : "is-active"}"><small title="Weekend Buy Point">Weekend</small><span class="status-text" style="color:${statusColor(row.review_data_available === false ? "NO_DATA" : row.ibd_entry_status)}">${esc(statusLabel(row.review_data_available === false ? "NO_DATA" : row.ibd_entry_status))}</span></div><div class="bp-status-line ${reviewUsesB(row) ? "is-active" : ""}"><small title="Midweek Buy Point">Midweek</small><span class="status-text" style="color:${statusColor(contextStatus(row,"B"))}">${esc(statusLabel(contextStatus(row,"B")))}</span></div></div>`
        : `<span class="status-text" style="color:${statusColor(status)}">${esc(statusLabel(status))}</span>`;
      const selected = String(state.industrySelected[state.period]) === String(row.code);
      const main = `<tr data-code="${code}" aria-expanded="${selected && isMobileReview()}" class="${selected ? "selected" : ""}">
        <td class="industry-code">${code}</td>
        <td class="industry-stock-rs">${rs === null || rs === undefined ? "N/A" : esc(String(rs))}</td>
        <td>${statusWithOut(row, statusHtml)}</td>
        <td class="industry-vs-ref${num(reviewDistance(row)) !== null && reviewDistance(row) < 0 ? " negative" : ""}">${esc(fmt(reviewDistance(row), "pct"))}</td>
      </tr>`;
      const detail = selected && isMobileReview()
        ? `<tr class="industry-detail-row"><td colspan="4">${mobileDetailHtml(row)}</td></tr>`
        : "";
      return main + detail;
    };
    return `<div class="industry-list" data-industry-list tabindex="0" aria-label="Industry review results">
      ${message ? `<div class="industry-notice" role="status">${esc(message)}</div>` : ""}
      ${groups.map((group) => {
        const opened = state.expandedIndustries.has(group.name);
        const rs = group.rs === null ? "N/A" : String(group.rs);
        return `<section class="industry-group">
          <button type="button" class="industry-group-toggle" data-action="toggle-industry" data-industry="${esc(group.name)}" aria-expanded="${opened}">
            <span class="industry-group-main">
              <span class="industry-group-line"><span class="industry-title"><svg class="industry-chevron" viewBox="0 0 24 24" width="18" height="18" aria-hidden="true" focusable="false"><path d="m9 5 7 7-7 7" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"/></svg><span class="industry-name" title="${esc(group.name)}">${esc(group.name)}</span></span><span class="industry-group-metrics"><span class="industry-group-rs">RS <strong>${esc(rs)}</strong></span><span class="industry-group-count">${group.rows.length} ${group.rows.length === 1 ? "stock" : "stocks"}</span><span class="industry-group-pulse">${group.actionable} Actionable · ${group.changed} ${changedLabel}</span></span></span>
              <span class="industry-top3" ${opened ? "hidden" : ""}>${group.rows.slice(0, 3).map((row) => {
                const value = provider?.stockRS(row.code);
                return `<span class="industry-chip">${esc(row.code)} <small>${value === null || value === undefined ? "N/A" : esc(String(value))}</small></span>`;
              }).join("")}</span>
            </span>
          </button>
          <div class="industry-group-body" ${opened ? "" : "hidden"}><table class="industry-stock-table" aria-label="${esc(group.name)} stocks">
            <thead><tr><th>CODE</th><th>RS</th><th>STATUS</th><th>VS REF</th></tr></thead>
            <tbody>${group.rows.map(codeRow).join("")}</tbody>
          </table></div>
        </section>`;
      }).join("")}
    </div>`;
  }

  function rememberViewScroll() {
    if (!state) return;
    const shell = app.querySelector(state.view === "STOCK" ? "[data-table-shell]" : "[data-industry-list]");
    if (shell) state.viewScroll[state.view] = shell.scrollTop;

  }

  function resultsHtml(rows, sortedLabel) {
    const selectedCode = state.view === "INDUSTRY" ? state.industrySelected[state.period] : state.selected[state.period];
    const selectedRow = rows.find((row) => String(row.code) === String(selectedCode)) || null;
    const activeFilters = advancedCount();
    return `
      <section class="results-section" data-view="${state.view}">
        <div class="results-toolbar">
          <div class="results-summary">${rows.length} Results</div>
          <div class="results-order-slot"></div>
          <button type="button" class="view-switch" data-action="toggle-view" aria-label="Switch to ${state.view === "STOCK" ? "Industry" : "Stock"} view" title="Switch to ${state.view === "STOCK" ? "Industry" : "Stock"} view">
            <svg viewBox="0 0 18 18" aria-hidden="true"><path d="M2 5h14M2 13h14M5 2v6M13 10v6" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg><span>${state.view === "STOCK" ? "Stock" : "Industry"}</span>
          </button>
          <button class="copy-button" data-action="copy-codes" aria-label="Copy ${rows.length} visible codes" title="Copy visible codes">Copy ${rows.length} Codes</button>
          <button class="mobile-filter-button" data-action="toggle-filters" data-count="${activeFilters || ""}" aria-expanded="${state.filtersExpanded}" aria-label="More Filters${activeFilters ? `, ${activeFilters} active` : ""}" title="More Filters">Filters${activeFilters ? ` · ${activeFilters}` : ""}</button>
        </div>
        ${selectedHtml(selectedRow)}
        ${tableHtml(rows).replace('class="table-shell"', `class="table-shell"${state.view !== "STOCK" ? " hidden" : ""}`)}
        ${industryHtml(rows).replace('class="industry-list"', `class="industry-list"${state.view !== "INDUSTRY" ? " hidden" : ""}`)}
      </section>`;
  }

  function selectedHtml(row) {
    if (!row) return `<div class="selected-strip empty"><span>${filterRows(rowsForPeriod()).length ? "Select a row · Use ↑↓ to review" : "No matching records found with current filter criteria."}</span></div>`;
    const near = isNearBreakout(row);
    const facts = reviewFacts(row);
    const referenceKey = near ? "Watch Trigger" :
      reviewUsesB(row) ? "Midweek Buy Point" :
      currentHasComparison() && bool(row.review_a_active) ? "Weekend Buy Point" : "Buy Point";
    const entryDate = dateText(facts.ibd_entry_date);
    const buyPointDate = dateText(row.buy_point_date);
    const referenceContext = near ? watchTargetSource(row) :
      reviewUsesB(row) ? dateText(row.review_b_date) : entryDate || buyPointDate;
    const contextLabel = near ? "Source" :
      reviewUsesB(row) ? "Snapshot" : entryDate ? "Entry" : "Buy Point Date";
    const referenceNote = `<strong class="selected-reference-primary">${referenceKey} ${fmt(reviewReferencePrice(row))}</strong>${referenceContext ? ` · ${contextLabel} ${esc(referenceContext)}` : ""}`;
    const pathNote = !reviewUsesB(row) && bool(row.review_a_active) && text(row.review_a_path, "").includes("→")
      ? `<span class="selected-reference">Path ${esc(row.review_a_path)}</span>` : "";
    const bNote = !near && bool(row.review_a_active) && bool(row.review_b_active)
      ? reviewUsesB(row)
        ? `<span class="selected-reference">↳ Weekend Buy Point ${fmt(row.review_a_price)} · ${esc(statusLabel(row.review_data_available === false ? "NO_DATA" : row.ibd_entry_status))} · ${esc(text(row.review_a_zone, "NO DATA"))}</span>`
        : `<span class="selected-reference">↳ Midweek Buy Point ${fmt(row.review_b_price)} · ${esc(readableMidweekEvent(text(row.review_b_display_event || row.review_b_event, "")))} · ${esc(statusLabel(contextStatus(row,"B")))} · ${esc(text(row.review_b_zone))}</span>`
      : "";
    const asOf = reviewUsesB(row) ? ` · As of ${esc(dateText(row.review_b_date))}` :
      bool(row.review_a_active)
        ? `${row.review_membership === "OUT" ? " · OUT" : ""}${row.review_a_as_of ? ` · As of ${esc(dateText(row.review_a_as_of))}` : " · NO DATA"}`
        : "";
    const baseDepth = num(facts.base_depth_pct);
    const baseDuration = num(facts.base_duration_weeks);
    const baseValue = baseDepth === null && baseDuration === null
      ? "—"
      : `${baseDepth === null ? "—" : fmt(baseDepth, "pct1")} · ${baseDuration === null ? "—" : `${fmt(baseDuration, "int")}W`}`;
    const ceiling = num(facts.ceiling);
    const ceilingDate = dateText(facts.ceiling_date);
    const breakoutDate = dateText(facts.breakout_date);
    const ceilingContext = ceiling === null && !ceilingDate
      ? ""
      : `Ceiling${ceiling === null ? "" : ` ${fmt(ceiling)}`}${ceilingDate ? ` · ${esc(ceilingDate)}` : ""}`;
    const baseContext = [ceilingContext, breakoutDate ? `BO ${esc(breakoutDate)}` : ""].filter(Boolean).join(" → ");
    const baseMobileLines = [
      ceiling === null ? "" : `<div>Ceiling ${fmt(ceiling)}</div>`,
      ceilingDate ? `<div>Start ${esc(ceilingDate)}</div>` : "",
      breakoutDate ? `<div>BO ${esc(breakoutDate)}</div>` : "",
    ].filter(Boolean).join("");
    const pullbackDepth = num(facts.pullback_pct);
    const pullbackDuration = num(facts.pullback_duration_weeks);
    const pullbackDry = facts.pullback_v_is_dry === null || facts.pullback_v_is_dry === undefined
      ? null : bool(facts.pullback_v_is_dry);
    const pullbackPeakDate = dateText(facts.pullback_peak_date);
    const pullbackPeakPrice = num(facts.pullback_peak_price);
    const pullbackVisible = pullbackDepth !== null || pullbackDuration !== null || pullbackDry !== null;
    const pullbackAnchor = pullbackPeakDate || pullbackPeakPrice !== null
      ? `Start ${esc(pullbackPeakDate || "—")}${pullbackPeakPrice === null ? "" : ` · Peak ${fmt(pullbackPeakPrice)}`}`
      : "";
    const pullbackMobileLines = [
      pullbackPeakDate ? `<div>Start ${esc(pullbackPeakDate)}</div>` : "",
      pullbackPeakPrice === null ? "" : `<div>Peak ${fmt(pullbackPeakPrice)}</div>`,
    ].filter(Boolean).join("");
    const pullbackValue = pullbackVisible
      ? `${pullbackDepth === null ? "—" : fmt(pullbackDepth, "pct1")} · ${pullbackDuration === null ? "—" : `${fmt(pullbackDuration, "int")}W`}${pullbackDry === null ? "" : ` · ${pullbackDry ? "Dry" : "Not Dry"}`}`
      : "—";
    const currentRs = num(row.rs_percentile);
    const rsValue = currentRs === null
      ? "N/A"
      : `${currentRs} <small>1M ${num(row.rs_1m_percentile) ?? "N/A"} · 3M ${num(row.rs_3m_percentile) ?? "N/A"} · 6M ${num(row.rs_6m_percentile) ?? "N/A"}</small>`;
    return `<div class="selected-strip" aria-label="Selected overview for ${esc(row.code)}">
      <div class="selected-cell selected-identity"><div class="selected-key">Selected Overview</div><div class="selected-value selected-code">${esc(row.code)}</div><div class="selected-industry" title="${esc(text(reviewIndustry(row)))}">${esc(text(reviewIndustry(row), "Industry N/A"))}</div><div class="selected-reference">${referenceNote}${asOf}</div>${pathNote}${bNote}</div>
      <div class="selected-cell selected-eps"><div class="selected-key">EPS YoY</div><div class="selected-value">${fmt(facts.eps_yoy_growth, "pct1")}</div></div>
      <div class="selected-cell selected-base"><div class="selected-key">Base</div><div class="selected-value">${baseValue}</div><div class="selected-hint selected-structure-compact">${baseContext || "Depth · Duration"}</div><div class="selected-structure-mobile">${baseMobileLines || "<div>Depth · Duration</div>"}</div></div>
      <div class="selected-cell selected-high"><div class="selected-key">To 52W High</div><div class="selected-value">${fmt(facts.dist_to_52w_high_pct, "pct1")}</div></div>
      <div class="selected-cell selected-pullback"><div class="selected-key">Pullback</div><div class="selected-value">${pullbackValue}</div>${pullbackAnchor ? `<div class="selected-hint selected-structure-compact">${pullbackAnchor}</div>` : pullbackVisible ? "" : '<div class="selected-hint selected-structure-compact">No evidence</div>'}<div class="selected-structure-mobile">${pullbackMobileLines || (pullbackVisible ? "" : "<div>No evidence</div>")}</div></div>
      <div class="selected-cell selected-rs"><div class="selected-key">RS Reference</div><div class="selected-value" title="${esc(rsTitle(row))}">${rsValue}</div></div>
    </div>`;
  }

  function isMobileReview() {
    return window.matchMedia?.("(max-width: 760px)")?.matches ?? false;
  }
  
  function mobileDetailHtml(row) {
    const near = isNearBreakout(row);
    const facts = reviewFacts(row);
    const referenceKey = near ? "Watch Trigger" :
      reviewUsesB(row) ? "Midweek Buy Point" :
      currentHasComparison() && bool(row.review_a_active) ? "Weekend Buy Point" : "Buy Point";
    const referenceContext = near ? watchTargetSource(row) :
      reviewUsesB(row) ? dateText(row.review_b_date) :
      dateText(facts.ibd_entry_date) || dateText(row.buy_point_date);
    const referenceContextLabel = near ? "Source" :
      reviewUsesB(row) ? "Snapshot" : dateText(facts.ibd_entry_date) ? "Entry" : "Buy Point Date";
    const position = num(facts.ibd_entry_close_position);
    const rangeRatio = num(facts.ibd_entry_breakout_range_ratio);
    const geometryFacts = [
      position === null ? "" : `pos ${position.toFixed(2)}`,
      rangeRatio === null ? "" : `rr ${rangeRatio.toFixed(2)}`,
    ].filter(Boolean).join(" · ");
    const entryVolume = num(reviewUsesB(row) ? row.review_b_entry_volume : row.ibd_entry_volume_ratio);
    const weeklyVolume = num(facts.volume_ratio);
    const entryPrimary = near ? "Pre-signal" : briefEntryReason(reviewEntryText(row).replace(/x$/, "×"));
    const entryFacts = [
      entryVolume === null ? "" : `Entry Vol ${fmt(entryVolume, "x")}`,
      weeklyVolume === null ? "" : `Weekly ${fmt(weeklyVolume, "x")}`,
    ].filter(Boolean).join(" · ");
  
    const baseDepth = num(facts.base_depth_pct);
    const baseDuration = num(facts.base_duration_weeks);
    const baseValue = baseDepth === null && baseDuration === null
      ? "—"
      : `${baseDepth === null ? "—" : fmt(baseDepth, "pct1")} · ${baseDuration === null ? "—" : `${fmt(baseDuration, "int")}W`}`;
    const ceiling = num(facts.ceiling);
    const ceilingDate = dateText(facts.ceiling_date);
    const breakoutDate = dateText(facts.breakout_date);
    const baseContext = [
      ceiling === null ? "" : `Ceiling ${fmt(ceiling)}`,
      ceilingDate ? `Start ${ceilingDate}` : "",
      breakoutDate ? `BO ${breakoutDate}` : "",
    ].filter(Boolean).join(" · ");
  
    const pullbackDepth = num(facts.pullback_pct);
    const pullbackDuration = num(facts.pullback_duration_weeks);
    const pullbackDry = facts.pullback_v_is_dry === null || facts.pullback_v_is_dry === undefined
      ? null : bool(facts.pullback_v_is_dry);
    const pullbackValue = pullbackDepth === null && pullbackDuration === null && pullbackDry === null
      ? "—"
      : [
        pullbackDepth === null ? "" : fmt(pullbackDepth, "pct1"),
        pullbackDuration === null ? "" : `${fmt(pullbackDuration, "int")}W`,
        pullbackDry === null ? "" : pullbackDry ? "Dry" : "Not Dry",
      ].filter(Boolean).join(" · ");
    const pullbackPeakDate = dateText(facts.pullback_peak_date);
    const pullbackPeakPrice = num(facts.pullback_peak_price);
    const pullbackContext = [
      pullbackPeakDate ? `Start ${pullbackPeakDate}` : "",
      pullbackPeakPrice === null ? "" : `Peak ${fmt(pullbackPeakPrice)}`,
    ].filter(Boolean).join(" · ");
  
    return `<div class="mobile-inline-review" aria-label="Review details for ${esc(row.code)}">
      <div class="mobile-detail-industry">${esc(text(reviewIndustry(row), "Industry N/A"))}</div>
      <div class="mobile-detail-price">
        <div><span>${referenceKey}</span><strong>${fmt(reviewReferencePrice(row))}</strong>${referenceContext ? `<small>${referenceContextLabel} ${esc(referenceContext)}</small>` : ""}</div>
        <div><span>Latest</span><strong>${fmt(reviewUsesB(row) ? row.review_b_close : row.latest_close)}</strong></div>
        <div><span>Vs Ref</span><strong>${fmt(reviewDistance(row), "pct")}</strong></div>
      </div>
      ${currentHasComparison() ? `<div class="mobile-event-breakdown">${changeLines(row)}</div>` : ""}
      ${!reviewUsesB(row) && bool(row.review_a_active) && text(row.review_a_path, "").includes("→") ? `<div class="mobile-detail-industry">Path ${esc(row.review_a_path)}</div>` : ""}
      ${bool(row.review_a_active) && bool(row.review_b_active)
        ? reviewUsesB(row)
          ? `<div class="mobile-detail-industry">↳ Weekend Buy Point ${fmt(row.review_a_price)} · ${esc(statusLabel(row.review_data_available === false ? "NO_DATA" : row.ibd_entry_status))} · ${esc(text(row.review_a_zone, "NO DATA"))}</div>`
          : `<div class="mobile-detail-industry">↳ Midweek Buy Point ${fmt(row.review_b_price)} · ${esc(readableMidweekEvent(text(row.review_b_display_event || row.review_b_event, "")))} · ${esc(statusLabel(contextStatus(row,"B")))} · ${esc(text(row.review_b_zone))}</div>`
        : ""}
      ${bool(row.review_a_active) && !reviewUsesB(row) ? `<div class="mobile-detail-industry">${esc(text(row.review_membership))}${row.review_a_as_of ? ` · As of ${esc(dateText(row.review_a_as_of))}` : " · NO DATA"}</div>` :
        reviewUsesB(row) ? `<div class="mobile-detail-industry">As of ${esc(dateText(row.review_b_date))}</div>` : ""}
      <div class="mobile-detail-review-grid">
        <div><span>Setup</span><strong class="mobile-detail-setup">${setupHtml(row)}</strong></div>
        <div><span>Geometry</span><strong>${esc(text(reviewUsesB(row) ? row.review_b_quality : row.ibd_breakout_quality, "—"))}</strong>${geometryFacts ? `<small>${esc(geometryFacts)}</small>` : ""}</div>
        <div><span>Entry</span><strong title="${esc(near ? "Pre-signal" : reviewEntryText(row))}">${esc(entryPrimary)}</strong>${entryFacts ? `<small>${esc(entryFacts)}</small>` : ""}</div>
      </div>
      <div class="mobile-detail-structure">
        <div><span>EPS YoY</span><strong>${fmt(facts.eps_yoy_growth, "pct1")}</strong></div>
        <div><span>To 52W High</span><strong>${fmt(facts.dist_to_52w_high_pct, "pct1")}</strong></div>
        <div class="mobile-detail-base"><span>Base</span><strong>${baseValue}</strong>${baseContext ? `<small>${esc(baseContext)}</small>` : ""}</div>
        <div class="mobile-detail-pullback"><span>Pullback</span><strong>${pullbackValue}</strong>${pullbackContext ? `<small>${esc(pullbackContext)}</small>` : ""}</div>
        <div class="mobile-detail-wide mobile-detail-rs"><span>RS Reference</span><strong data-mobile-rs-reference="${esc(row.code)}">—</strong></div>
      </div>
    </div>`;
  }
  
  function removeMobileDetail() {
    const shell = app.querySelector("[data-table-shell]");
    shell?.querySelector(".mobile-detail-row")?.remove();
    shell?.removeAttribute("data-review-expanded");
    app.querySelectorAll("tbody tr[data-code][aria-expanded=\"true\"]").forEach((row) => row.setAttribute("aria-expanded", "false"));
    app.dispatchEvent(new CustomEvent("mobile-review-lock-change"));
  }
  
  function renderMobileDetail(currentRows) {
    removeMobileDetail();
    if (!isMobileReview()) return;
  
    const selectedCode = state.selected[state.period];
    if (!selectedCode) return;
    const selectedRow = currentRows.find((row) => String(row.code) === String(selectedCode));
    const shell = app.querySelector("[data-table-shell]");
    const mainRow = shell?.querySelector(`tbody tr[data-code="${CSS.escape(String(selectedCode))}"]`);
    if (!selectedRow || !shell || !mainRow) return;
  
    const detail = document.createElement("tr");
    detail.className = "mobile-detail-row";
    detail.dataset.mobileDetail = "true";
    const cell = document.createElement("td");
    cell.colSpan = Math.max(1, mainRow.children.length);
    cell.innerHTML = mobileDetailHtml(selectedRow);
    detail.appendChild(cell);
    mainRow.insertAdjacentElement("afterend", detail);
    mainRow.setAttribute("aria-expanded", "true");
    shell.dataset.reviewExpanded = "true";
    app.dispatchEvent(new CustomEvent("mobile-review-lock-change"));
  }

  function keepReviewRowVisibleInTable(shell, target) {
    const shellRect = shell.getBoundingClientRect();
    const rowRect = target.getBoundingClientRect();
    const headerHeight = shell.querySelector("thead")?.getBoundingClientRect().height ?? 0;
    const visibleTop = shellRect.top + headerHeight;
    let delta = 0;
    if (rowRect.top < visibleTop) delta = rowRect.top - visibleTop;
    else if (rowRect.bottom > shellRect.bottom) delta = rowRect.bottom - shellRect.bottom;
    if (Math.abs(delta) > 0.5) shell.scrollTop = Math.max(0, shell.scrollTop + delta);
  }

  function renderSelection(currentRows, { focusTable = false, scrollCode = null } = {}) {
    const selectedCode = state.selected[state.period];
    const selectedRow = currentRows.find((row) => String(row.code) === String(selectedCode)) || null;
    const strip = app.querySelector(".selected-strip");
    if (strip) {
      const template = document.createElement("template");
      template.innerHTML = selectedHtml(selectedRow).trim();
      const replacement = template.content.firstElementChild;
      if (replacement) strip.replaceWith(replacement);
    }

    app.querySelectorAll("[data-table-shell] tbody tr[data-code]").forEach((row) => {
      const selected = String(row.dataset.code) === String(selectedCode);
      row.classList.toggle("selected", selected);
      row.setAttribute("aria-expanded", isMobileReview() && selected ? "true" : "false");
    });

    renderMobileDetail(currentRows);

    const shell = app.querySelector("[data-table-shell]");
    if (shell && scrollCode) {
      const target = shell.querySelector(`tr[data-code="${CSS.escape(String(scrollCode))}"]`);
      if (target) keepReviewRowVisibleInTable(shell, target);
    }
    if (focusTable) shell?.focus({ preventScroll: true });
  }

  // Selecting an industry stock is an in-place update, just like the Stock view.
  // Do not rerender the page: preserve group expansion and the user's scroll position.
  function renderIndustrySelection(currentRows) {
    const selectedCode = state.industrySelected[state.period];
    const selectedRow = currentRows.find((row) => String(row.code) === String(selectedCode)) || null;
    const strip = app.querySelector(".selected-strip");
    if (strip) {
      const template = document.createElement("template");
      template.innerHTML = selectedHtml(selectedRow).trim();
      const replacement = template.content.firstElementChild;
      if (replacement) strip.replaceWith(replacement);
    }
    app.querySelectorAll(".industry-stock-table tbody tr[data-code]").forEach((row) => {
      const selected = String(row.dataset.code) === String(selectedCode);
      row.classList.toggle("selected", selected);
      row.setAttribute("aria-expanded", isMobileReview() && selected ? "true" : "false");
    });
    app.querySelectorAll(".industry-detail-row").forEach((detail) => detail.remove());
    if (!selectedRow || !isMobileReview()) return;
    const mainRow = app.querySelector(`.industry-stock-table tbody tr[data-code="${CSS.escape(String(selectedCode))}"]`);
    if (!mainRow) return;
    const detail = document.createElement("tr");
    detail.className = "industry-detail-row";
    const cell = document.createElement("td");
    cell.colSpan = 4;
    cell.innerHTML = mobileDetailHtml(selectedRow);
    detail.appendChild(cell);
    mainRow.insertAdjacentElement("afterend", detail);
  }

  function tableHtml(rows) {
    if (!rows.length) return `<div class="table-shell"><div class="no-results">No matching records.</div></div>`;
    const comparison = currentHasComparison();
    const columns = [
      ["code", "Code"],
      ...(comparison ? [["review_change_label", "Change"]] : []),
      ["ibd_entry_status", "Stage / Status"],
      ["ibd_candidate_rule", "Setup"],
      ["current_vs_ibd_candidate_pct", "Vs Reference"],
      ["ibd_breakout_quality", "Breakout Price Quality"],
      ["latest_close", "Latest"],
      ["ibd_entry_vol_or_reject", "Entry / Reason"],
      ["volume_ratio", "Weekly Vol"],
      ["rs_percentile", "RS"],
      ["industry_rs", "IND RS"],
    ];
    const selected = state.selected[state.period];
    return `<div class="table-shell" tabindex="0" data-table-shell><table class="review-table"><thead><tr>${columns.map(([field, label]) => `<th data-field="${esc(field)}">${esc(label)}${field === "review_change_label" ? '<span class="change-help" title="Still = unchanged since the previous snapshot · NEW = first observed Midweek buy point · No Prior = comparison unavailable">ⓘ</span>' : ""}</th>`).join("")}</tr></thead><tbody>${rows.map((row) => `<tr data-code="${esc(row.code)}" aria-expanded="false" class="${String(row.code) === String(selected) ? "selected" : ""}">${columns.map(([field]) => `<td data-field="${esc(field)}" data-sort-value="${field === "ibd_entry_status" ? esc(statusLabel(displayStatus(row))) : ""}" class="${field === "code" ? "code-cell" : ""}">${cellHtml(row, field)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
  }

  function cellHtml(row, field) {
    const value = row[field];
    if (field === "review_change_label") return changeLines(row);
    if (field === "ibd_entry_status") {
      const status = displayStatus(row);
      const statusText = status === "NO_DATA" ? '<span class="status-text">NO DATA</span>'
        : `<span class="status-text" style="color:${statusColor(status)}">${esc(statusLabel(status))}</span>`;
      if (currentHasComparison() && bool(row.review_a_active) && bool(row.review_b_active)) {
        const weekend = row.review_data_available === false ? "NO_DATA" : row.ibd_entry_status;
        const make = (src,status,active) => `<div class="bp-status-line ${active ? "is-active" : ""}"><small title="${src} Buy Point">${src}</small><span class="status-text" style="color:${statusColor(status)}">${esc(statusLabel(status))}</span></div>`;
        return statusWithOut(row,`<div class="bp-status-lines">${make("Weekend",weekend,!reviewUsesB(row))}${make("Midweek",contextStatus(row,"B"),reviewUsesB(row))}</div>`);
      }
      return statusWithOut(row, statusText);
    }
    if (field === "code") {
      if (!currentHasComparison() || !bool(row.review_has_value_change)) return esc(row.code);
      // Match the same visible source/event as Change; raw cumulative Weekend
      // history must never masquerade as today's mobile Ticker change.
      const items = changeItems(row).items;
      if (!items.length) return esc(row.code);
      const picked = (reviewUsesB(row) && items.find((item) => item[0] === "Midweek")) || items[0];
      const event = picked[2];
      const label = event === "NEW" ? "New Point" :
        event === "CHANGED" ? "Point Changed" :
        event === "POOL OUT" ? "Pool OUT" :
        event === "POOL IN" ? "Pool IN" :
        event === "TO WEEKEND" ? "To Weekend" :
        /→ BELOW$/.test(event) ? "↓ Below" :
        /→ EXT$/.test(event) || /→ EXTENDED$/.test(event) ? "↑ Extended" :
        /→ ZONE$/.test(event) || /→ ACTIONABLE$/.test(event) ? "→ Buy Zone" : "→ Changed";
      return `${esc(row.code)}<small class="mobile-change-hint ${eventTone(event)}">${esc(label)}</small>`;
    }
    if (field === "ibd_candidate_rule") return setupHtml(row);
    if (field === "current_vs_ibd_candidate_pct") return esc(fmt(reviewDistance(row), "pct"));
    if (field === "ibd_breakout_quality") { const quality = reviewUsesB(row) ? row.review_b_quality : value; return `<span class="quality-text ${qualityClass(quality)}">${esc(text(quality))}</span>`; }
    if (field === "latest_close") return esc(fmt(reviewUsesB(row) ? row.review_b_close : value));
    if (field === "volume_ratio") return esc(fmt(reviewWeeklyVolume(row), "x"));
    if (field === "industry_rs") return '<span class="industry-rs-cell">—</span>';
    if (field === "rs_percentile") {
      const current = num(value);
      return `<span title="${esc(rsTitle(row))}">${current === null ? "N/A" : esc(String(current))}</span>`;
    }
    if (field === "ibd_entry_vol_or_reject") {
      if (isNearBreakout(row)) return "Pre-signal";
      const raw = reviewEntryText(row).replace(/x$/, "×");
      const label = briefEntryReason(raw);
      return label === raw ? esc(label) : `<span title="${esc(raw)}">${esc(label)}</span>`;
    }
    return esc(text(value));
  }

  function warningsHtml() {
    const warnings = data.meta.warnings || [];
    if (!warnings.length || state.period !== "MIDWEEK") return "";
    return `<div class="warning-stack">${warnings.map((warning) => `<div class="warning">⚠ ${esc(warning)}</div>`).join("")}</div>`;
  }

  function footerHtml() {
    return `<div class="footer-note">Static snapshot · source: Yfinance_data authoritative BreakoutFollow pool · RS reference: Fred6725/rs-log</div>`;
  }


  // Keep both result panes mounted: view changes only switch visibility, not app.innerHTML.
  function switchReviewView(rows) {
    const section = app.querySelector(".results-section");
    if (!section) return;
    section.dataset.view = state.view;
    const stock = section.querySelector(".table-shell");
    const industry = section.querySelector("[data-industry-list]");
    if (stock) stock.hidden = state.view !== "STOCK";
    if (industry) industry.hidden = state.view !== "INDUSTRY";
    const toggle = section.querySelector('[data-action="toggle-view"]');
    if (toggle) {
      const next = state.view === "STOCK" ? "Industry" : "Stock";
      const label = toggle.querySelector("span");
      if (label) label.textContent = state.view === "STOCK" ? "Stock" : "Industry";
      toggle.setAttribute("aria-label", "Switch to " + next + " view");
      toggle.title = "Switch to " + next + " view";
    }
    const selection = state.view === "STOCK" ? state.selected : state.industrySelected;
    const code = selection[state.period];
    const selectedRow = rows.find((row) => String(row.code) === String(code)) || null;
    const strip = section.querySelector(".selected-strip");
    if (strip) {
      const template = document.createElement("template");
      template.innerHTML = selectedHtml(selectedRow).trim();
      const replacement = template.content.firstElementChild;
      if (replacement) strip.replaceWith(replacement);
    }
    const active = state.view === "STOCK" ? stock : industry;
    if (active) active.scrollTop = state.viewScroll[state.view];
    if (state.view === "INDUSTRY" && state.industrySelected[state.period]) {
      renderIndustrySelection(rows);
    } else if (state.view === "STOCK" && state.selected[state.period]) {
      renderMobileDetail(rows);
    }
  }

  function toggleIndustryCard(button) {
    const name = button.dataset.industry;
    const expanded = button.getAttribute("aria-expanded") !== "true";
    if (expanded) state.expandedIndustries.add(name);
    else state.expandedIndustries.delete(name);
    button.setAttribute("aria-expanded", String(expanded));
    const card = button.closest(".industry-group");
    const preview = card?.querySelector(".industry-top3");
    const detail = card?.querySelector(".industry-group-body");
    if (preview) preview.hidden = expanded;
    if (detail) detail.hidden = !expanded;
  }

  // A source refresh replaces only the industry data pane, never the entire Dashboard.
  let industryRefreshPending = false;
  function refreshIndustryReference() {
    if (app.hidden) { industryRefreshPending = true; return; }
    industryRefreshPending = false;
    if (!data || !state) return;
    const prior = app.querySelector("[data-industry-list]");
    if (!prior) return;
    const rows = sortRows(filterRows(rowsForPeriod())).rows;
    const template = document.createElement("template");
    template.innerHTML = industryHtml(rows).trim();
    const replacement = template.content.firstElementChild;
    if (!replacement) return;
    replacement.hidden = state.view !== "INDUSTRY";
    const position = prior.scrollTop;
    prior.replaceWith(replacement);
    replacement.scrollTop = position;
    bindIndustryEvents(rows);
  }

  function render() {
    if (!data || !state) return;

    const sourceRows = rowsForPeriod();
    const counts = filterCounts(sourceRows);
    const filtered = filterRows(sourceRows);
    const sorted = sortRows(filtered);
    const selection = state.view === "INDUSTRY" ? state.industrySelected : state.selected;
    const selectedCode = selection[state.period];
    if (selectedCode && !sorted.rows.some((row) => String(row.code) === String(selectedCode))) {
      selection[state.period] = null;
    }
    if (app.querySelector(".results-section")?.dataset.view === state.view) rememberViewScroll();
    app.innerHTML = `${headerHtml(sourceRows)}${warningsHtml()}${queueHtml(sourceRows, counts)}${filtersHtml(sourceRows)}${resultsHtml(sorted.rows, sorted.label)}${footerHtml()}`;
    bindEvents(sorted.rows);
    if (state.view === "STOCK") renderMobileDetail(sorted.rows);
    const shell = app.querySelector(state.view === "STOCK" ? "[data-table-shell]" : "[data-industry-list]");
    if (shell) shell.scrollTop = state.viewScroll[state.view];
    renderedMobile = isMobileReview();
  }

  function bindIndustryEvents(currentRows) {
    app.querySelectorAll('.industry-group-toggle').forEach((button) => {
      button.addEventListener("click", () => toggleIndustryCard(button));
    });
    app.querySelectorAll(".industry-stock-table tbody tr[data-code]").forEach((row) => {
      row.addEventListener("click", () => {
        const code = row.dataset.code;
        state.industrySelected[state.period] =
          String(state.industrySelected[state.period]) === String(code) ? null : code;
        renderIndustrySelection(currentRows);
      });
    });
    const industryShell = app.querySelector("[data-industry-list]");
    if (industryShell) industryShell.addEventListener("keydown", (event) => {
      if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
      // Collapsed group rows remain mounted in the DOM but are not reviewable.
      const visibleRows = [...industryShell.querySelectorAll(".industry-stock-table tbody tr[data-code]")]
        .filter((row) => !row.closest(".industry-group-body")?.hidden);
      if (!visibleRows.length) return;
      event.preventDefault();
      event.stopPropagation();
      const current = state.industrySelected[state.period];
      let index = visibleRows.findIndex((row) => row.dataset.code === current);
      if (index < 0) index = event.key === "ArrowDown" ? -1 : visibleRows.length;
      index = Math.min(visibleRows.length - 1, Math.max(0, index + (event.key === "ArrowDown" ? 1 : -1)));
      const target = visibleRows[index];
      // Clicking the current row toggles selection off; arrow-key clamping
      // at either boundary must instead leave the selection in place.
      if (target.dataset.code !== current) target.click();
      // Scroll the industry container only; never move the entire Review page.
      const shellRect = industryShell.getBoundingClientRect();
      const rowRect = target.getBoundingClientRect();
      if (rowRect.top < shellRect.top) industryShell.scrollTop += rowRect.top - shellRect.top;
      else if (rowRect.bottom > shellRect.bottom) industryShell.scrollTop += rowRect.bottom - shellRect.bottom;
    });
  }

  function bindEvents(currentRows = []) {
    app.querySelectorAll("[data-action]").forEach((element) => {
      if (element.dataset.action === "toggle-industry") return;
      element.addEventListener("click", async () => {
        const action = element.dataset.action;
        if (action === "period") {
          if (!element.disabled) resetPeriodState(element.dataset.value);
          render();
        } else if (action === "scope") {
          state.scope = element.dataset.value;
          render();
        } else if (action === "quick") {
          const field = element.dataset.field;
          const value = element.dataset.value;
          state[field] = state[field] === value ? "ALL" : value;
          // A and B filters refer to different buy points; never intersect them.
          if (field === "change" && state.change !== "ALL") state.newBuyPoint = "ALL";
          if (field === "newBuyPoint" && state.newBuyPoint !== "ALL") state.change = "ALL";
          render();
        } else if (action === "status") {
          const value = element.dataset.value;
          state.status = state.status === value ? "ALL" : value;
          render();
        } else if (action === "toggle-filters") {
          state.filtersExpanded = !state.filtersExpanded;
          render();
        } else if (action === "reset-filters") {
          resetAdvanced();
          render();
        } else if (action === "toggle-view") {
          rememberViewScroll();
          state.view = state.view === "STOCK" ? "INDUSTRY" : "STOCK";
          switchReviewView(currentRows);

        } else if (action === "copy-codes") {
          if (state.view === "INDUSTRY") {
            await copyCodes(industryStockRows(currentRows).map((row) => row.code), element);
          } else {
            const visible = [...app.querySelectorAll("[data-table-shell] tbody tr[data-code]")]
              .map((row) => row.dataset.code).filter(Boolean);
            await copyCodes(visible.length ? visible : currentRows.map((row) => row.code), element);
          }
        }
      });
    });

    const route = app.querySelector('[data-control="route"]');
    if (route) route.addEventListener("change", () => { state.route = route.value; render(); });

    bindRange("distance-min", (value, element) => {
      const lower = Number(element.min);
      state.distanceMin = Math.abs(value - lower) < 1e-9 ? null : value;
      if (state.distanceMax !== null && state.distanceMin !== null && state.distanceMin > state.distanceMax) state.distanceMax = state.distanceMin;
    });
    bindRange("distance-max", (value, element) => {
      const upper = Number(element.max);
      state.distanceMax = Math.abs(value - upper) < 1e-9 ? null : value;
      if (state.distanceMin !== null && state.distanceMax !== null && state.distanceMax < state.distanceMin) state.distanceMin = state.distanceMax;
    });
    bindRange("entry-volume", (value, element) => { state.entryVolumeMin = Math.abs(value - Number(element.min)) < 1e-9 ? null : value; });
    bindRange("weekly-volume", (value, element) => { state.weeklyVolumeMin = Math.abs(value - Number(element.min)) < 1e-9 ? null : value; });

    app.querySelectorAll("tbody tr[data-code]").forEach((row) => {
      if (!row.closest("[data-table-shell]")) return;
      row.addEventListener("click", () => {
        const code = row.dataset.code;
        if (isMobileReview()) {
          state.selected[state.period] = String(state.selected[state.period]) === String(code) ? null : code;
          renderSelection(currentRows, { scrollCode: state.selected[state.period] });
          return;
        }
        state.selected[state.period] = code;
        renderSelection(currentRows, { focusTable: true });
      });
    });

    bindIndustryEvents(currentRows);
    const reviewShell = app.querySelector("[data-table-shell]");
    if (reviewShell) reviewShell.addEventListener("keydown", (event) => handleArrow(event, currentRows, state.period));
  }

  function bindRange(name, update) {
    const element = app.querySelector(`[data-control="${name}"]`);
    if (!element) return;
    element.addEventListener("change", () => {
      update(Number(element.value), element);
      render();
    });
  }

  function handleArrow(event, rows, key) {
    if (!["ArrowDown", "ArrowUp"].includes(event.key) || !rows.length) return;
    event.preventDefault();
    const current = state.selected[key];
    let index = rows.findIndex((row) => String(row.code) === String(current));
    if (index < 0) index = event.key === "ArrowDown" ? -1 : rows.length;
    index += event.key === "ArrowDown" ? 1 : -1;
    index = Math.max(0, Math.min(rows.length - 1, index));
    state.selected[key] = String(rows[index].code);
    renderSelection(rows, { focusTable: true, scrollCode: rows[index].code });
  }

  async function copyCodes(codes, button) {
    const clean = codes.map((code) => String(code).trim()).filter(Boolean);
    const payload = clean.join(", ");
    let success = false;
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(payload);
        success = true;
      }
    } catch (_) {
      success = false;
    }
    if (!success) {
      const area = document.createElement("textarea");
      area.value = payload;
      area.style.position = "fixed";
      area.style.left = "-9999px";
      document.body.appendChild(area);
      area.select();
      try { success = document.execCommand("copy"); } catch (_) { success = false; }
      area.remove();
    }
    const original = button.textContent;
    button.classList.add(success ? "success" : "fail");
    button.textContent = success ? `✓ Copied ${clean.length}` : "Copy failed";
    setTimeout(() => {
      button.classList.remove("success", "fail");
      button.textContent = original;
    }, 1600);
  }

  async function boot() {
    await window.BFDashboardData.loadPool(payload => {
      data = payload;
      state = initialState();
      render();
    });
  }

  function showBootError(error) {
    data = null;
    state = null;
    renderedMobile = null;
    app.innerHTML = `<section class="error-card"><div class="boot-mark"></div><div><strong>Dashboard data unavailable</strong><span>${esc(error?.message || error)}</span></div></section>`;
  }

  // The selected overview is CSS-responsive, but inline detail rows are
  // generated by JS. Reconcile them on a breakpoint change before navigation
  // restores the list anchor, without replacing the results or resetting state.
  function syncSelectionLayout() {
    if (app.hidden || !data || !state || renderedMobile === isMobileReview()) return;
    const rows = filterRows(rowsForPeriod());
    if (state.view === "INDUSTRY") renderIndustrySelection(rows);
    else renderMobileDetail(rows);
    renderedMobile = isMobileReview();
  }

  window.matchMedia?.("(max-width: 760px)")?.addEventListener?.("change", syncSelectionLayout);
  app.addEventListener("bf-rs-updated", refreshIndustryReference);
  app.addEventListener("bf-view-shown", () => {
    if (industryRefreshPending) refreshIndustryReference();
    syncSelectionLayout();
  });
  window.BFDashboardData.initializeOnShow([app], boot, showBootError);
})();
