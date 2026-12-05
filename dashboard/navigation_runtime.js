(() => {
  "use strict";
  const panels = new Map([...document.querySelectorAll("[data-dashboard-view]")]
    .map(panel => [panel.dataset.dashboardView, panel]));
  const dock = document.querySelector(".dashboard-dock");
  const handle = dock.querySelector(".dock-handle");
  const items = dock.querySelector(".dock-items");
  const buttons = [...items.querySelectorAll("[data-dock-view]")];
  const scrollSelectors = "[data-table-shell], [data-industry-list], .watch-table-wrap";
  const positions = new Map();
  let current = null;
  let hideTimer = null;
  const desktop = matchMedia("(width > 760px)");
  const hover = matchMedia("(hover: hover) and (pointer: fine)");

  function route() {
    const key = location.hash.slice(1);
    return panels.has(key) ? key : "pool";
  }

  function scrollContainers(panel) {
    return [...panel.querySelectorAll(scrollSelectors)];
  }

  // Keep the visible row/group anchored if an asynchronous RS update reorders
  // a hidden list. Pixel position remains the fallback when no row is visible.
  const anchorSelector = "tr[data-code], tr[data-structure-code], [data-industry]";
  function anchorKey(node) {
    return node.dataset.code ?? node.dataset.structureCode ?? node.dataset.industry;
  }

  function captureList(list) {
    if (!list.getClientRects().length) return null;
    const bounds = list.getBoundingClientRect();
    const anchor = [...list.querySelectorAll(anchorSelector)].find(node => {
      const rect = node.getBoundingClientRect();
      return rect.height > 0 && rect.bottom > bounds.top && rect.top < bounds.bottom;
    });
    return {
      top: list.scrollTop,
      anchor: anchor ? anchorKey(anchor) : null,
      offset: anchor ? anchor.getBoundingClientRect().top - bounds.top : 0,
    };
  }

  function restoreList(list, saved) {
    if (!saved || !list.getClientRects().length) return;
    list.scrollTop = saved.top;
    if (saved.anchor == null) return;
    const anchor = [...list.querySelectorAll(anchorSelector)].find(node =>
      anchorKey(node) === saved.anchor && node.getClientRects().length);
    if (anchor) list.scrollTop += anchor.getBoundingClientRect().top
      - list.getBoundingClientRect().top - saved.offset;
  }

  function activate(key, updateUrl = true) {
    if (!panels.has(key) || key === current) return;
    if (current !== null) {
      const previous = panels.get(current);
      positions.set(current, {
        windowY: window.scrollY,
        lists: scrollContainers(previous).map(captureList),
      });
      previous.dispatchEvent(new Event("bf-view-hidden"));
      previous.hidden = true;
    }
    current = key;
    const next = panels.get(key);
    next.hidden = false;
    document.title = next.querySelector("h1")?.textContent || "Breakout Pool";
    buttons.forEach(button => button.setAttribute("aria-pressed", String(button.dataset.dockView === key)));
    if (updateUrl) history.replaceState(null, "", key === "pool" ? location.pathname + location.search : "#" + key);
    next.dispatchEvent(new Event("bf-view-shown"));
    const saved = positions.get(key);
    if (saved) {
      scrollContainers(next).forEach((list, index) => restoreList(list, saved.lists[index]));
    }
    window.scrollTo(0, saved?.windowY ?? 0);
  }

  function setOpen(open) {
    clearTimeout(hideTimer);
    dock.classList.toggle("is-open", open);
    handle.setAttribute("aria-expanded", String(open));
    handle.setAttribute("aria-label", open ? "Hide navigation" : "Show navigation");
    items.inert = desktop.matches && !open;
  }

  function scheduleHide() {
    clearTimeout(hideTimer);
    hideTimer = setTimeout(() => {
      if (!dock.matches(":hover") && !dock.contains(document.activeElement)) setOpen(false);
    }, 180);
  }

  function syncLayout() {
    setOpen(!desktop.matches);
  }

  handle.addEventListener("click", event => {
    if (!desktop.matches) return;
    if (hover.matches && event.detail > 0) setOpen(true);
    else setOpen(!dock.classList.contains("is-open"));
  });
  dock.addEventListener("pointerenter", () => {
    if (desktop.matches && hover.matches) setOpen(true);
  });
  dock.addEventListener("pointerleave", () => {
    if (desktop.matches && hover.matches) {
      // Mouse activation should not pin the dock open through button focus.
      if (dock.contains(document.activeElement) && !document.activeElement.matches(":focus-visible")) {
        document.activeElement.blur();
      }
      scheduleHide();
    }
  });
  dock.addEventListener("focusout", scheduleHide);
  dock.addEventListener("keydown", event => {
    if (event.key === "Escape" && desktop.matches) {
      handle.focus();
      setOpen(false);
    }
  });
  document.addEventListener("pointerdown", event => {
    if (desktop.matches && !dock.contains(event.target)) setOpen(false);
  });
  buttons.forEach(button => button.addEventListener("click", () => {
    activate(button.dataset.dockView);
    if (desktop.matches && !hover.matches) setOpen(false);
  }));
  document.addEventListener("click", event => {
    const link = event.target.closest("[data-dashboard-link]");
    if (!link || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    activate(link.dataset.dashboardLink);
  });
  window.addEventListener("hashchange", () => activate(route(), false));
  desktop.addEventListener("change", syncLayout);
  syncLayout();
  activate(route(), false);
})();
