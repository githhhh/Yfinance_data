(() => {
  "use strict";
  const panel = document.querySelector("[data-dashboard-view='pullback']");
  const period = panel.querySelector("[data-pullback-period]");
  const allPending = panel.querySelector("[data-pullback-all]");
  const date = panel.querySelector("[data-pullback-date]");
  const list = panel.querySelector("[data-pullback-groups]");
  const open = {complete: new Set(), midweek: new Set()};
  let snapshot;
  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text) node.textContent = text;
    if (className) node.className = className;
    return node;
  }
  function render() {
    if (!snapshot) return;
    const active = period.value;
    const view = snapshot[active];
    date.textContent = view.comparison_date && view.date
      ? view.comparison_date + " → " + view.date
      : view.date || "";
    if (view.baseline_date) date.textContent += " · Pending baseline " + view.baseline_date;
    list.replaceChildren();
    const groups = allPending.checked ? view.groups
      : view.groups.filter(group => group.count > 0 || group.previous_count > 0);
    if (!view.available || groups.length === 0) {
      list.append(element("p", view.available ? "No Confirm events" : "Comparison unavailable", "watch-subtitle"));
      return;
    }
    for (const group of groups) {
      const key = JSON.stringify([group.sector, group.industry]);
      const details = element("details", "", "pullback-group");
      details.open = open[active].has(key);
      details.addEventListener("toggle", () => {
        if (details.open) open[active].add(key);
        else open[active].delete(key);
      });
      const summary = element("summary");
      const name = element("span", group.industry);
      if (group.sector) name.title = group.sector;
      let count = "Confirm " + group.count;
      if (group.previous_count !== null && (active === "complete" || group.previous_count !== group.count)) {
        count = "Confirm " + group.previous_count + " → " + group.count;
      } else {
        const added = group.tickers.filter(ticker => ticker.change === "added").length;
        const removed = group.tickers.filter(ticker => ticker.change === "removed").length;
        if (added && removed) count += " · +" + added + " −" + removed;
      }
      const metrics = element("span", "", "pullback-metrics");
      metrics.append(element("span", "Pending " + group.pending_count, "pullback-pending"),
        element("span", count, "pullback-count"));
      summary.append(name, metrics);
      const rows = element("ul");
      if (!group.tickers.length) rows.append(element("li", "No Confirm events"));
      for (const ticker of group.tickers) {
        const row = element("li");
        row.append(element("strong", ticker.code));
        if (ticker.change === "added") row.append(element("span", "Added"));
        if (ticker.change === "removed") row.append(element("span", "Removed"));
        if (ticker.change === "previous_week") row.append(element("span", "Prior week"));
        if (ticker.change === "current_week") row.append(element("span", "This week"));
        if (ticker.change === "both_weeks") row.append(element("span", "Both weeks"));
        rows.append(row);
      }
      details.append(summary, rows);
      list.append(details);
    }
  }
  period.addEventListener("change", render);
  allPending.addEventListener("change", render);
  window.BFDashboardData.initializeOnShow([panel], () => window.BFDashboardData.loadPullback(payload => {
    snapshot = payload;
    period.options[1].disabled = !payload.midweek.available && !payload.midweek.date;
    period.value = payload.default_period === "midweek" && !period.options[1].disabled ? "midweek" : "complete";
    render();
  }), () => list.replaceChildren(element("p", "Comparison unavailable", "watch-subtitle")));
})();
