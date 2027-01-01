(() => {
  "use strict";
  const requests = new Map();
  async function load(path, validate, prepare) {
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
    // Share the network result, never the view's initialization callback.
    const request = requests.get(path);
    const payload = await request;
    try {
      prepare(payload);
      return payload;
    } catch (error) {
      if (requests.get(path) === request) requests.delete(path);
      throw error;
    }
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
        for (const panel of panels) panel.dataset.initialized = "true";
        for (const panel of panels) panel.dispatchEvent(new Event("bf-ready"));
      } catch (error) {
        status = "error";
        onError(error);
      }
    }
    for (const panel of panels) panel.addEventListener("bf-view-shown", attempt);
    if (panels.some(panel => !panel.hidden)) attempt();
  }
  const isRecord = value => value !== null && typeof value === "object" && !Array.isArray(value);
  const isRows = value => Array.isArray(value) && value.every(isRecord);
  let resolvePoolReady;
  const poolReady = new Promise(resolve => { resolvePoolReady = resolve; });
  let resolveReferenceReady;
  const referenceReady = new Promise(resolve => { resolveReferenceReady = resolve; });
  window.BFDashboardData = Object.freeze({
    loadPool: async prepare => {
      const payload = await load("./data/dashboard.json", payload =>
        isRecord(payload?.meta) && isRows(payload.views?.weekend?.rows)
          && isRows(payload.views?.midweek?.rows)
          && isRecord(payload.ui?.flow_meta) && isRecord(payload.ui?.status_meta)
          && Array.isArray(payload.ui?.setup_options), prepare);
      resolvePoolReady(payload);
      resolveReferenceReady();
      return payload;
    },
    // Pool metadata remains tied to a successfully rendered Pool; the shared
    // RS source can also start after a direct secondary-view render.
    whenPoolReady: () => poolReady,
    whenReferenceReady: () => referenceReady,
    loadWatch: async prepare => {
      const payload = await load("./data/pool_exit_watch.json", payload =>
        typeof payload?.available === "boolean" && isRecord(payload.dates)
          && isRows(payload.complete) && isRows(payload.midweek)
          && (payload.structure == null || isRows(payload.structure.rows)), prepare);
      resolveReferenceReady();
      return payload;
    },
    loadPullback: async prepare => {
      const payload = await load("./data/pullback_confirm.json", payload =>
        ["complete", "midweek"].every(key => typeof payload?.[key]?.available === "boolean"
          && ["pending", "current", "previous"].every(field => {
            const codes = payload[key].members?.[field];
            return (field === "previous" && codes === null)
              || (Array.isArray(codes) && codes.every(code => typeof code === "string" && code.trim())
                && new Set(codes).size === codes.length);
          })
          && isRecord(payload[key].snapshot_industries)
          && (() => {
            const {pending,current,previous} = payload[key].members;
            const codes = new Set([...pending,...current,...(previous || [])]);
            const frozen = payload[key].snapshot_industries;
            return Object.keys(frozen).length === codes.size && [...codes].every(code =>
              Object.hasOwn(frozen,code) && typeof frozen[code] === "string" && frozen[code].trim());
          })()
          && isRows(payload[key].groups)
          && payload[key].groups.every(group => isRows(group.tickers))), prepare);
      resolveReferenceReady();
      return payload;
    },
    initializeOnShow,
  });
})();
