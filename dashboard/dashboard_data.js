(() => {
  "use strict";
  const requests = new Map();
  function load(path) {
    if (!requests.has(path)) {
      const request = fetch(path, { cache: "no-store" })
        .then(response => {
          if (!response.ok) throw new Error(`HTTP ${response.status}`);
          return response.json();
        })
        .catch(error => {
          requests.delete(path);
          throw error;
        });
      requests.set(path, request);
    }
    return requests.get(path);
  }
  window.BFDashboardData = Object.freeze({
    loadPool: () => load("./data/dashboard.json"),
    loadWatch: () => load("./data/pool_exit_watch.json"),
  });
})();
