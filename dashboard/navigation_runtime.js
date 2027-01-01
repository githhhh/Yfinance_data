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
  let inspection = null;
  const backBar = document.getElementById("inspection-bar");
  backBar.querySelector("button").addEventListener("click",()=>history.back());
  let hideTimer = null;
  const desktop = matchMedia("(width > 760px) and (hover: hover) and (pointer: fine)");

  function route() {
    const key = location.hash.slice(1);
    return panels.has(key) ? key : "industry";
  }

  function scrollContainers(panel) {
    return [...panel.querySelectorAll(scrollSelectors)];
  }

  // Size the active list from its actual document position, not a fixed vh
  // cap. Keep a usable scroll area on short windows where controls already
  // occupy most of the viewport; the outer page can scroll in that case.
  function fitDesktopList(panel = panels.get(current)) {
    if (!desktop.matches || !panel || panel.hidden) return;
    const list = scrollContainers(panel).find(node => node.getClientRects().length);
    if (!list) return;
    const padding = parseFloat(getComputedStyle(panel).paddingBottom) || 0;
    const footer = panel.querySelector(".footer-note")?.getBoundingClientRect().height || 0;
    const viewport = document.documentElement.clientHeight;
    const top = list.getBoundingClientRect().top + window.scrollY;
    const height = Math.floor(Math.max(Math.min(240, viewport * .4), viewport - top - padding - footer));
    const property = list.matches("[data-industry-list]") ? "--industry-list-max-height" : "--stock-list-max-height";
    const value = height + "px";
    if (panel.style.getPropertyValue(property) !== value) {
      panel.style.setProperty(property, value);
    }
  }

  // Panel size changes cover wrapping, fonts and detail panels. DOM changes
  // also cover replacement of a list with an identically sized one and
  // Stock/Industry visibility changes. Batch updates before the next paint.
  let fitFrame = 0;
  function scheduleListFit() {
    if (!desktop.matches || fitFrame) return;
    fitFrame = requestAnimationFrame(() => {
      fitFrame = 0;
      fitDesktopList();
    });
  }
  const panelResize = new ResizeObserver(scheduleListFit);
  const panelMutation = new MutationObserver(scheduleListFit);
  function observeListLayout(panel) {
    panelResize.disconnect();
    panelMutation.disconnect();
    if (!desktop.matches || !panel) return;
    panelResize.observe(panel);
    panelMutation.observe(panel, {childList: true, subtree: true, attributes: true, attributeFilter: ["hidden"]});
    fitDesktopList(panel);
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
      // A temporary inspection has its own position. Never replace the
      // saved Dock position with the jump target's scroll offset.
      if (inspection) {
        inspection.observer.disconnect();
        delete previous.dataset.inspecting;
        inspection.restore?.();
        inspection=null;
        backBar.hidden=true;
      } else positions.set(current, {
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
    if (updateUrl) history.replaceState(null, "", key === "industry" ? location.pathname + location.search : "#" + key);
    next.dispatchEvent(new Event("bf-view-shown"));
    observeListLayout(next);
    const saved = positions.get(key);
    if (saved) {
      scrollContainers(next).forEach((list, index) => restoreList(list, saved.lists[index]));
    }
    window.scrollTo(0, saved?.windowY ?? 0);
  }

  // A drill-down is explicit. Ordinary Dock visits restore the prior view.
  function inspect(key, detail, push = true) {
    const panel = panels.get(key);
    // Preserve the overview as a real Back destination. Simple Dock changes
    // still replace the active route and do not accumulate history entries.
    if (push) history.pushState({industryTarget:key,detail},"","#"+key);
    activate(key,false);
    const session = inspection = {};
    panel.dataset.inspecting="true";
    const origin = "From "+(detail.industry || "Industry")+" · "+detail.code;
    const label = backBar.querySelector("span");
    label.title=origin;
    function updateLabel(){
      const selected=[...panel.querySelectorAll('tr.selected,tr[aria-selected="true"]')]
        .find(row=>row.getClientRects().length);
      const code=selected?.dataset.code || selected?.dataset.structureCode;
      label.textContent=origin+(code && code!==detail.code?" → "+code:"");
    }
    session.observer=new MutationObserver(updateLabel);
    session.observer.observe(panel,{subtree:true,childList:true,attributes:true,attributeFilter:["aria-selected","class","hidden"]});
    updateLabel();
    backBar.hidden=false;
    scheduleListFit();
    const reveal = () => {
      if (inspection !== session) return;
      panel.dispatchEvent(new CustomEvent("bf-inspect",{detail:{
        ...detail, restoreOnLeave:fn=>{ session.restore=fn; }
      }}));
      requestAnimationFrame(()=>{
        if (inspection !== session) return;
        const target = [...panel.querySelectorAll("tr[data-code],tr[data-structure-code]")]
          .find(row=>row.getClientRects().length && (row.dataset.code ?? row.dataset.structureCode)===detail.code);
        target?.scrollIntoView({block:"center"});
      });
    };
    if (panel.dataset.initialized) reveal();
    else {
      const pending = new AbortController();
      panel.addEventListener("bf-ready",()=>{pending.abort();reveal();},{once:true,signal:pending.signal});
      panel.addEventListener("bf-view-hidden",()=>pending.abort(),{once:true,signal:pending.signal});
    }
  }
  window.BFNavigation = Object.freeze({inspect});

  function setOpen(open) {
    clearTimeout(hideTimer);
    dock.classList.toggle("is-open", open);
    handle.setAttribute("aria-expanded", String(open));
    handle.setAttribute("aria-label", open ? "Hide navigation" : "Show navigation");
    items.inert = desktop.matches && !open;
  }

  function scheduleHide() {
    if (!desktop.matches) return;
    clearTimeout(hideTimer);
    hideTimer = setTimeout(() => {
      if (!dock.matches(":hover") && !dock.contains(document.activeElement)) setOpen(false);
    }, 180);
  }

  function syncLayout() {
    setOpen(!desktop.matches);
    observeListLayout(panels.get(current));
  }

  handle.addEventListener("click", event => {
    if (!desktop.matches) return;
    if (event.detail > 0) setOpen(true);
    else setOpen(!dock.classList.contains("is-open"));
  });
  dock.addEventListener("pointerenter", () => {
    if (desktop.matches) setOpen(true);
  });
  dock.addEventListener("pointerleave", () => {
    if (desktop.matches) {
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
    if (inspection && button.dataset.dockView==="industry") history.back();
    else activate(button.dataset.dockView);
  }));
  document.addEventListener("click", event => {
    const link = event.target.closest("[data-dashboard-link]");
    if (!link || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    activate(link.dataset.dashboardLink);
  });
  window.addEventListener("popstate",({state})=>{
    if (state?.industryTarget===route() && current==="industry" && state.detail?.code)
      inspect(state.industryTarget,state.detail,false);
  });
  window.addEventListener("hashchange", () => activate(route(), false));
  desktop.addEventListener("change", syncLayout);
  window.addEventListener("resize", scheduleListFit);
  syncLayout();
  activate(route(), false);
})();
