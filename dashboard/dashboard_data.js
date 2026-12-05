(() => {
  "use strict";
  const requests = new Map();
  function load(path, validate) {
    if (!requests.has(path)) {
      const request = fetch(path, { cache: "no-store" })
        .then(response => {
          if (!response.ok) throw new Error(`HTTP ${response.status}`);
          return response.json();
        })
        .then(payload => {
          if (!validate(payload)) throw new Error("Dashboard payload is incomplete");
          return payload;
        })
        .catch(error => {
          requests.delete(path);
          throw error;
        });
      requests.set(path, request);
    }
    return requests.get(path);
  }
  // Each consumer initializes once successfully; a failed attempt remains
  // eligible on the next visit. The shared loader deduplicates their requests.
  function initializeOnShow(panels, initialize, onError = () => {}) {
    let status = "idle";
    async function attempt() {
      if (status === "loading" || status === "ready") return;
      status = "loading";
      try {
        await initialize();
        status = "ready";
      } catch (error) {
        status = "error";
        onError(error);
      }
    }
    for (const panel of panels) panel.addEventListener("bf-view-shown", attempt);
    if (panels.some(panel => !panel.hidden)) attempt();
  }
  const isRecord = value => value !== null && typeof value === "object" && !Array.isArray(value);
  window.BFDashboardData = Object.freeze({
    loadPool: () => load("./data/dashboard.json", payload =>
      isRecord(payload?.meta) && Array.isArray(payload.views?.weekend?.rows)
        && Array.isArray(payload.views?.midweek?.rows)
        && isRecord(payload.ui?.flow_meta) && isRecord(payload.ui?.status_meta)
        && Array.isArray(payload.ui?.setup_options)),
    loadWatch: () => load("./data/pool_exit_watch.json", payload =>
      typeof payload?.available === "boolean" && isRecord(payload.dates)
        && Array.isArray(payload.complete) && Array.isArray(payload.midweek)
        && (payload.structure == null || Array.isArray(payload.structure.rows))),
    initializeOnShow,
  });
})();
