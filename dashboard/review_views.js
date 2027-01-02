(() => {
  "use strict";
  // Shared presentation only: every caller supplies its already-filtered facts.
  const esc = value => String(value ?? "").replaceAll("&","&amp;").replaceAll("<","&lt;")
    .replaceAll(">","&gt;").replaceAll('"',"&quot;").replaceAll("'","&#039;");
  const rank = value => typeof value === "number" && Number.isFinite(value) ? value : -1;
  const reference = () => window.BFIndustryRS;
  const stockRS = code => reference()?.stockRS?.(code) ?? null;
  const rsText = value => value == null ? "N/A" : String(value);

  const dryScoreText = value => Number.isInteger(value) && value >= 0 && value <= 3 ? value + "/3" : "—";
  const dryScoreHelp = "缩量评分，以下三项各计 1 分：成交量趋势下降、平均成交量低于峰值时的 10 期均量、至少一期成交量低于该基准的一半。仅供参考。";

  function groupRows(rows, project = group => group, provider = reference()) {
    const grouped = new Map();
    for (const row of rows) {
      const name = provider?.industryForCode?.(row.code) || "Unclassified";
      if (!grouped.has(name)) grouped.set(name, {name, rs:provider?.industryRS?.(name) ?? null, rows:[]});
      grouped.get(name).rows.push(row);
    }
    return [...grouped.values()].map(project).map(group => ({
      ...group, rows:[...group.rows].sort((a,b) => rank(stockRS(b.code))-rank(stockRS(a.code))
        || String(a.code).localeCompare(String(b.code)))
    })).sort((a,b) => rank(b.rs)-rank(a.rs) || a.name.localeCompare(b.name));
  }

  function buttonHtml(view) {
    const label = view === "STOCK" ? "Stock" : "Industry";
    const next = view === "STOCK" ? "Industry" : "Stock";
    return `<button type="button" class="view-switch" data-action="toggle-view" aria-label="Switch to ${next} view" title="切换到${next === "Stock" ? "个股" : "行业"}视角">
      <svg viewBox="0 0 18 18" aria-hidden="true"><path d="M2 5h14M2 13h14M5 2v6M13 10v6" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg><span>${label}</span>
    </button>`;
  }

  function pane(root, view) {
    return view === "STOCK" ? root.querySelector("[data-view-stock]") || root.querySelector("[data-table-shell]") || root.querySelector(".table-shell")
      : root.querySelector("[data-industry-list]");
  }
  function rememberScroll(root, state) {
    const active = pane(root,state.view);
    if (active && !active.hidden) state.viewScroll[state.view] = active.scrollTop;
  }
  function applyView(root,state) {
    root.dataset.view = state.view;
    const stock = pane(root,"STOCK"), industry = pane(root,"INDUSTRY");
    if (stock) stock.hidden = state.view !== "STOCK";
    if (industry) industry.hidden = state.view !== "INDUSTRY";
    const toggle = root.querySelector('[data-action="toggle-view"]');
    if (toggle) {
      const next = state.view === "STOCK" ? "Industry" : "Stock";
      const label = toggle.querySelector("span");
      if (label) label.textContent = state.view === "STOCK" ? "Stock" : "Industry";
      toggle.setAttribute("aria-label","Switch to " + next + " view");
      toggle.title = next === "Stock" ? "切换到个股视角" : "切换到行业视角";
    }
    const active = pane(root,state.view);
    if (active) active.scrollTop = state.viewScroll[state.view] ?? 0;
  }
  function toggleView(root,state) {
    rememberScroll(root,state);
    state.view = state.view === "STOCK" ? "INDUSTRY" : "STOCK";
    applyView(root,state);
  }
  function createState(view = "STOCK") {
    return {view, expandedIndustries:new Set(),viewScroll:{STOCK:0,INDUSTRY:0}};
  }
  function mountToggle(root,state,onChange) {
    root.querySelector("[data-view-switch-slot]").innerHTML = buttonHtml(state.view);
    root.querySelector('[data-action="toggle-view"]').addEventListener("click",()=>{
      toggleView(root,state);
      onChange?.();
    });
    applyView(root,state);
  }
  function countHtml(group) {
    return `<span class="industry-group-count">${group.rows.length} ${group.rows.length===1?"stock":"stocks"}</span>`;
  }
  // Each metric supplies a label, a raw sort value, and optionally a formatter.
  // Keep the model independent of the formatted labels (%, dates, status badges).
  const sortMemory = new WeakMap();
  function industryHtml({groups, expanded, columns, rowHtml, metrics, values,
    emptyText="No matching records.", loading=false, notice="", label="Industry review results",
    summary=()=>"", scope=label, rating=stockRS, headings=["行业","相对强度"], help={}}) {
    const wrap = content => `<div class="industry-list" data-industry-list data-scope="${esc(scope)}" tabindex="0" aria-label="${esc(label)}">${content}</div>`;
    if (loading) return wrap('<div class="industry-notice" role="status">Loading industry reference…</div>');
    if (!groups.length) return wrap(`<div class="no-results">${esc(emptyText)}</div>`);
    const fields = [[headings[0],g=>g.name],[headings[1],g=>g.rs,v=>`<span class="industry-group-rs"><span class="metric-prefix">RS </span>${esc(rsText(v))}</span>`],...metrics];
    const head = (name,i) => `<button type="button" data-rank="${i}" class="rank-button"${help[name]?` title="${esc(help[name])}"`:""}>${esc(name)}</button>`;
    const header = fields.map(([name],i)=>`<div role="columnheader">${head(name,i)}</div>`).join("");
    return wrap(`${notice ? `<div class="industry-notice" role="status">${esc(notice)}</div>` : ""}
      <div class="sector-grid" style="--metrics:${fields.length-1}">
      <div class="sector-head" role="row">${header}</div>
      ${groups.map((group,index)=>{
        const opened = expanded.has(group.name);
        const keys = fields.map(([,get])=>get(group));
        const cells = fields.slice(1).map(([, ,format,highlight],i)=>{
          const value = keys[i+1];
          const mark = highlight && value != null ? value>0?" data-present":" data-empty" : "";
          return `<span class="metric"${mark}>${format?format(value,group):esc(value??"—")}</span>`;
        }).join("");
        const body = group.rows.map((row,i)=>{
          const raw = values ? values(row) : [row.code,rating(row.code)];
          return rowHtml(row).replace("<tr ",`<tr data-origin="${i}" data-values="${esc(JSON.stringify(raw))}" `);
        }).join("");
        return `<section class="industry-group" data-origin="${index}" data-values="${esc(JSON.stringify(keys))}">
          <button type="button" class="industry-group-toggle" data-action="toggle-industry" data-industry="${esc(group.name)}" aria-expanded="${opened}" title="${esc(summary(group)||group.name)}">
            <span class="industry-title"><svg class="industry-chevron" viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="m9 5 7 7-7 7" fill="none" stroke="currentColor" stroke-width="2.3"/></svg><span class="industry-name">${esc(group.name)}</span></span>${cells}
          </button>
          <div class="industry-group-body" ${opened?"":"hidden"}>
            <table class="industry-stock-table" aria-label="${esc(group.name)} stocks" data-columns="${columns.length}">
              <thead><tr>${columns.map((name,i)=>`<th>${head(name,i)}</th>`).join("")}</tr></thead>
              <tbody>${body}</tbody></table>
          </div>
        </section>`;
      }).join("")}</div>`);
  }

  function bindSorting(shell, expanded) {
    if (!sortMemory.has(expanded)) sortMemory.set(expanded,new Map());
    const memory=sortMemory.get(expanded);
    function connect(head,body,group) {
      const buttons=[...head.querySelectorAll("[data-rank]")];
      const key=JSON.stringify([shell.dataset.scope,group,buttons.map(b=>b.textContent)]);
      const initial={field:1,direction:"desc"};
      function apply(move) {
        const state=memory.get(key)||initial;
        for (const [i,button] of buttons.entries()) {
          const active=state.field===i;
          const dir=active ? state.direction==="asc"?"ascending":"descending" : "none";
          button.parentElement.setAttribute("aria-sort",dir);
          button.dataset.direction=dir;
        }
        if (!move) return;
        const rows=[...body.children].filter(el=>el.hasAttribute("data-values")).map(el=>({
          el, value:JSON.parse(el.dataset.values)[state.field],
          detail:el.nextElementSibling?.matches(".industry-detail-row")?el.nextElementSibling:null
        })).sort((a,b)=>a.el.dataset.origin-b.el.dataset.origin);
        const ordered=window.BFSecondaryTable.order(rows,state,r=>r.value);
        for (const {el,detail} of ordered) {
          body.append(el);
          if (detail) body.append(detail);
        }
      }
      apply(memory.has(key));
      buttons.forEach((b,field)=>b.addEventListener("click",()=>{
        const prior=memory.get(key)||initial;
        const first=field===0?"asc":"desc";
        if(prior.field!==field) memory.set(key,{field,direction:first});
        else if(prior.direction===first) memory.set(key,{field,direction:first==="asc"?"desc":"asc"});
        else memory.delete(key);
        const top=shell.scrollTop;
        apply(true);
        // Sorting industries below the fold must reveal the new leaders.
        // Sorting stocks should leave their industry in place.
        shell.scrollTop=group===null ? 0 : top;
      }));
    }
    const grid=shell.querySelector(".sector-grid");
    if(!grid)return;
    connect(grid.firstElementChild,grid,null);
    for(const table of grid.querySelectorAll(".industry-stock-table")){
      connect(table.tHead,table.tBodies[0],table.closest("section").querySelector("[data-industry]").dataset.industry);
    }
  }

  function referencePresentation(hasRows) {
    const provider = reference();
    const status = provider?.status?.();
    return {
      loading:hasRows && (!provider || status==="loading"),
      notice:status==="error" ? "Industry RS unavailable · showing available stock classifications." : ""
    };
  }
  function toggleIndustryCard(button, expandedIndustries) {
    const name = button.dataset.industry;
    const expanded = button.getAttribute("aria-expanded") !== "true";
    if (expanded) expandedIndustries.add(name);
    else expandedIndustries.delete(name);
    button.setAttribute("aria-expanded", String(expanded));
    const card = button.closest(".industry-group");
    const detail = card?.querySelector(".industry-group-body");
    if (detail) detail.hidden = !expanded;
  }
  function bindIndustryEvents(industryShell, expanded, onSelect, selectedCode) {
    if (!industryShell) return;
    bindSorting(industryShell,expanded);
    industryShell.querySelectorAll(".industry-group-toggle").forEach(button =>
      button.addEventListener("click",()=>{
        const closing=button.getAttribute("aria-expanded")==="true";
        const code=selectedCode();
        if (closing && code && [...button.closest(".industry-group").querySelectorAll("tr[data-code]")]
          .some(row=>row.dataset.code===code)) onSelect(code);
        toggleIndustryCard(button,expanded);
      }));
    industryShell.querySelectorAll(".industry-stock-table tbody tr[data-code]").forEach(row => {
      row.addEventListener("click",()=>{
        onSelect(row.dataset.code);
        const detail = row.nextElementSibling;
        if (!detail?.matches(".industry-detail-row")) return;
        const bounds = industryShell.getBoundingClientRect();
        const height = industryShell.querySelector(".sector-head")?.offsetHeight || 0;
        const bottom = Math.min(bounds.bottom,window.innerHeight-
          (parseFloat(getComputedStyle(industryShell).scrollPaddingBottom)||0));
        const extra = detail.getBoundingClientRect().bottom-bottom;
        const room = row.getBoundingClientRect().top-bounds.top-height;
        if (extra>0 && room>0) industryShell.scrollTop+=Math.min(extra,room);
      });
    });
    industryShell.addEventListener("keydown", (event) => {
      if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
      const visibleRows = [...industryShell.querySelectorAll(".industry-stock-table tbody tr[data-code]")]
        .filter(row=>!row.closest(".industry-group-body")?.hidden);
      if (!visibleRows.length) return;
      event.preventDefault();
      event.stopPropagation();
      const current = selectedCode();
      let index = visibleRows.findIndex(row=>row.dataset.code===current);
      if (index<0) index = event.key==="ArrowDown"?-1:visibleRows.length;
      index = Math.min(visibleRows.length-1,Math.max(0,index+(event.key==="ArrowDown"?1:-1)));
      const target = visibleRows[index];
      if (target.dataset.code!==current) target.click();
      const bounds = industryShell.getBoundingClientRect();
      const shellRect = {top:bounds.top+(industryShell.querySelector(".sector-head")?.offsetHeight||0),bottom:bounds.bottom};
      const rowRect = target.getBoundingClientRect();
      if (rowRect.top < shellRect.top) industryShell.scrollTop += rowRect.top-shellRect.top;
      else if (rowRect.bottom > shellRect.bottom) industryShell.scrollTop += rowRect.bottom-shellRect.bottom;
    });
  }

  // Replace only the industry pane when filters or reference facts change.
  function replaceIndustry(root, html, state, onSelect, selectedCode) {
    const prior = pane(root,"INDUSTRY");
    const template = document.createElement("template");
    template.innerHTML = html.trim();
    const next = template.content.firstElementChild;
    next.hidden = state.view !== "INDUSTRY";
    const position = prior.scrollTop;
    prior.replaceWith(next);
    if (!next.hidden) next.scrollTop = position;
    bindIndustryEvents(next,state.expandedIndustries,onSelect,selectedCode);
    return next;
  }

  function updateIndustrySelection(root, code, detailHtml = null) {
    const shell = pane(root,"INDUSTRY");
    if (!shell) return;
    const mobile = window.matchMedia?.("(max-width: 760px)")?.matches && Boolean(detailHtml);
    let target = null;
    shell.querySelectorAll("tbody tr[data-code]").forEach(row=>{
      const selected = code!=null && String(row.dataset.code)===String(code);
      row.classList.toggle("selected",selected);
      row.setAttribute("aria-expanded",String(Boolean(mobile && selected)));
      row.setAttribute("aria-selected",String(selected));
      if (selected) target=row;
    });
    shell.querySelectorAll(".industry-detail-row").forEach(row=>row.remove());
    if (!target || !mobile) return;
    const detail = document.createElement("tr");
    detail.className = "industry-detail-row";
    const cell = document.createElement("td");
    cell.colSpan = target.children.length;
    cell.innerHTML = detailHtml;
    detail.appendChild(cell);
    target.insertAdjacentElement("afterend",detail);
  }

  window.BFReviewViews = Object.freeze({groupRows,buttonHtml,createState,mountToggle,
    rememberScroll,applyView,toggleView,countHtml,industryHtml,referencePresentation,
    toggleIndustryCard,bindIndustryEvents,replaceIndustry,updateIndustrySelection,stockRS,rsText,dryScoreText,dryScoreHelp});
})();
