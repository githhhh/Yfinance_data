(() => {
  "use strict";
  // Presentation only. Keep the incoming authority order until a user sorts.
  // Nulls are always last; equal values retain their original relative order.
  function order(rows, state, valueFor) {
    if (!state) return rows;
    const sign = state.direction === "desc" ? -1 : 1;
    const missing = value => value == null || value === "" || (typeof value === "number" && !Number.isFinite(value));
    return rows.map(row => ({row, value:valueFor(row, state.field)})).sort((a, b) => {
      const left = a.value, right = b.value;
      if (missing(left)) return missing(right) ? 0 : 1;
      if (missing(right)) return -1;
      const result = typeof left === "number" && typeof right === "number"
        ? left - right : String(left).localeCompare(String(right), undefined, {numeric:true, sensitivity:"base"});
      return sign * result;
    }).map(item => item.row);
  }

  function attach(root, getState, setState, onChange, resetButton = null) {
    const headers = [...root.querySelectorAll("[data-secondary-sort]")].map(header => {
      const field = header.dataset.secondarySort;
      const label = header.textContent.trim();
      const button = document.createElement("button");
      button.type = "button";
      button.className = "secondary-sort-button";
      button.setAttribute("aria-label", "Sort by " + label);
      const text = document.createElement("span");
      text.className = "secondary-sort-label";
      text.textContent = label;
      const icon = document.createElement("span");
      icon.className = "secondary-sort-icon";
      icon.setAttribute("aria-hidden", "true");
      button.append(text, icon);
      header.replaceChildren(button);
      button.addEventListener("click", () => {
        const previous = getState();
        const first = field === "rs" ? "desc" : "asc";
        const second = first === "asc" ? "desc" : "asc";
        const next = previous?.field !== field ? {field, direction:first}
          : previous.direction === first ? {field, direction:second} : null;
        setState(next);
        sync();
        onChange();
      });
      return {header, button, icon, field};
    });
    function sync() {
      const state = getState();
      for (const {header, button, icon, field} of headers) {
        const active = state?.field === field;
        const direction = active ? state.direction : null;
        if (header.tagName === "TH") header.setAttribute("aria-sort", direction === "asc" ? "ascending" : direction === "desc" ? "descending" : "none");
        else button.setAttribute("aria-pressed", String(active));
        icon.textContent = direction === "asc" ? "▲" : direction === "desc" ? "▼" : "";
      }
      if (resetButton) resetButton.hidden = !state;
    }
    resetButton?.addEventListener("click", () => { setState(null); sync(); onChange(); });
    sync();
    return sync;
  }

  function rsValue(code) {
    return window.BFIndustryRS?.stockRS?.(code) ?? null;
  }

  function rsDisplay(code) {
    const display = window.BFIndustryRS?.stockDisplay?.(code);
    if (display != null) return display;
    const value = rsValue(code);
    return value == null ? "—" : String(value);
  }

  function refreshReferenceInfo(panel) {
    const reference = window.BFIndustryRS?.stockReference?.();
    const node = panel.querySelector("[data-secondary-rs-info]");
    if (!node) return;
    node.textContent = reference?.sourceDate ? "RS · " + reference.sourceDate
      + (reference.status === "error" ? " · refresh failed" : "")
      : reference?.status === "error" ? "RS unavailable" : "RS loading…";
    node.title = "Latest public RS reference (not the observation-date RS or official IBD RS)."
      + (reference?.status === "error" && reference?.sourceDate ? " Refresh failed; last successful session shown." : "");
  }

  window.BFSecondaryTable = Object.freeze({order, attach, rsValue, rsDisplay, refreshReferenceInfo});
})();
