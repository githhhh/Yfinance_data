(() => {
  "use strict";
  const panel = document.querySelector("[data-dashboard-view='pullback']");
  const period = panel.querySelector("[data-pullback-period]");
  const allPending = panel.querySelector("[data-pullback-all]");
  const date = panel.querySelector("[data-pullback-date]");
  const list = panel.querySelector("[data-pullback-groups]");
  const header = panel.querySelector("[data-pullback-sort]");
  const table = window.BFSecondaryTable;
  const open = {complete: new Set(), midweek: new Set()};
  const groupSort = {complete: null, midweek: null};
  const tickerSorts = new Map();
  let snapshot, renderedPeriod;
  let refreshTickers = [];
  const syncSort = table.attach(header, () => groupSort[period.value],
    state => { groupSort[period.value] = state; }, render, panel.querySelector("[data-pullback-reset]"));

  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text) node.textContent = text;
    if (className) node.className = className;
    return node;
  }
  const changeLabels = {added:"Added", removed:"Removed", previous_week:"Prior week",
    current_week:"This week", both_weeks:"Both weeks"};

  function render() {
    if (!snapshot) return;
    // Capture the actual open state before rebuilding, even if a toggle event
    // is still queued. Each period and group keeps its own state and sorting.
    if (renderedPeriod) {
      for (const details of list.querySelectorAll("details[data-group-key]")) {
        if (details.open) open[renderedPeriod].add(details.dataset.groupKey);
        else open[renderedPeriod].delete(details.dataset.groupKey);
      }
    }
    const active = period.value;
    const view = snapshot[active];
    renderedPeriod = active;
    table.refreshReferenceInfo(panel);
    syncSort();
    date.textContent = view.comparison_date && view.date
      ? view.comparison_date + " → " + view.date
      : view.date || "";
    if (view.baseline_date) date.textContent += " · Pending baseline " + view.baseline_date;
    list.replaceChildren();
    refreshTickers = [];
    let groups = allPending.checked ? view.groups
      : view.groups.filter(group => group.count > 0 || group.previous_count > 0);
    header.hidden = !view.available || groups.length === 0;
    if (header.hidden) {
      list.append(element("p", view.available ? "No Confirm events" : "Comparison unavailable", "watch-subtitle"));
      return;
    }
    groups = table.order(groups, groupSort[active], (group, field) =>
      ({industry:group.industry, pending:group.pending_count, confirm:group.count})[field]);
    for (const group of groups) {
      const key = JSON.stringify([group.sector, group.industry]);
      const sortKey = JSON.stringify([active, key]);
      const details = element("details", "", "pullback-group");
      details.dataset.groupKey = key;
      details.open = open[active].has(key);
      const summary = element("summary");
      const name = element("span", group.industry);
      if (group.sector) name.title = group.sector;
      let count = String(group.count);
      if (group.previous_count !== null && (active === "complete" || group.previous_count !== group.count)) {
        count = group.previous_count + " → " + group.count;
      } else {
        const added = group.tickers.filter(ticker => ticker.change === "added").length;
        const removed = group.tickers.filter(ticker => ticker.change === "removed").length;
        if (added && removed) count += " · +" + added + " −" + removed;
      }
      summary.append(name, element("span", String(group.pending_count), "pullback-pending"),
        element("span", count, "pullback-count"));
      details.append(summary);
      const rows = element("ul");
      function renderTickers() {
        rows.replaceChildren();
        const tickers = table.order(group.tickers, tickerSorts.get(sortKey), (ticker, field) =>
          ({code:ticker.code, rs:table.rsValue(ticker.code), change:changeLabels[ticker.change] || ""})[field]);
        if (!tickers.length) rows.append(element("li", "No Confirm events", "pullback-no-tickers"));
        for (const ticker of tickers) {
          const row = element("li");
          row.dataset.ticker = ticker.code;
          row.append(element("strong", ticker.code), element("span", table.rsDisplay(ticker.code), "pullback-rs"),
            element("span", changeLabels[ticker.change] || "—"));
          rows.append(row);
        }
      }
      if (group.tickers.length) {
        const tickerHeader = element("div", "", "pullback-ticker-header");
        for (const [field, label] of [["code","Code"],["rs","RS"],["change","Change"]]) {
          const cell = element("span", label);
          cell.dataset.secondarySort = field;
          tickerHeader.append(cell);
        }
        table.attach(tickerHeader, () => tickerSorts.get(sortKey), state => {
          if (state) tickerSorts.set(sortKey, state);
          else tickerSorts.delete(sortKey);
        }, renderTickers);
        details.append(tickerHeader);
        refreshTickers.push(() => {
          if (tickerSorts.get(sortKey)?.field === "rs") renderTickers();
          else rows.querySelectorAll("[data-ticker]").forEach(row => {
            row.querySelector(".pullback-rs").textContent = table.rsDisplay(row.dataset.ticker);
          });
        });
      }
      renderTickers();
      details.append(rows);
      list.append(details);
    }
  }
  period.addEventListener("change", render);
  allPending.addEventListener("change", render);
  document.getElementById("app").addEventListener("bf-rs-updated", () => {
    if (!snapshot) return;
    table.refreshReferenceInfo(panel);
    refreshTickers.forEach(refresh => refresh());
  });
  window.BFDashboardData.initializeOnShow([panel], () => window.BFDashboardData.loadPullback(payload => {
    snapshot = payload;
    period.options[1].disabled = !payload.midweek.available && !payload.midweek.date;
    period.value = payload.default_period === "midweek" && !period.options[1].disabled ? "midweek" : "complete";
    render();
  }), () => {
    header.hidden = true;
    list.replaceChildren(element("p", "Comparison unavailable", "watch-subtitle"));
  });
})();
