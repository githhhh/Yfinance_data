(() => {
  "use strict";
  const panel = document.querySelector("[data-dashboard-view='pullback']");
  const period = panel.querySelector("[data-pullback-period]");
  const allPending = panel.querySelector("[data-pullback-all]");
  const date = panel.querySelector("[data-pullback-date]");
  const stockBody = panel.querySelector("[data-pullback-rows]");
  const stockShell = panel.querySelector("[data-view-stock]");
  const table = window.BFSecondaryTable;
  const views = window.BFReviewViews;
  const state = views.createState("INDUSTRY");
  const periods = Object.fromEntries(["complete","midweek"].map(key =>
    [key,{expanded:new Set(),snapshotExpanded:new Set(),sort:null,stock:null,industry:null,scroll:{STOCK:0,INDUSTRY:0}}]));
  const active = () => periods[period.value];
  let snapshot, renderedPeriod;
  const esc = value => String(value ?? "").replaceAll("&","&amp;").replaceAll("<","&lt;")
    .replaceAll(">","&gt;").replaceAll('"',"&quot;").replaceAll("'","&#039;");
  const changeLabels = {added:"Added",removed:"Removed",previous_week:"Prior week",
    current_week:"This week",both_weeks:"Both weeks"};
  const syncSort = table.attach(stockShell, () => active().sort,
    value => { active().sort=value; }, render, panel.querySelector("[data-pullback-reset]"));

  // Use frozen code membership, not historical sector/industry labels, for all
  // event comparisons. Reclassification changes only the display grouping.
  function membership(view, kind) {
    const {pending,current,previous} = view.members;
    const p = new Set(pending), c = new Set(current), prior = new Set(previous || []);
    return [...new Set([...current,...(previous || []),...pending])].map(code => {
      const now=c.has(code), before=prior.has(code);
      const change = previous === null ? "" : kind === "complete"
        ? (now ? (before?"both_weeks":"current_week") : (before?"previous_week":""))
        : (now&&!before?"added":before&&!now?"removed":"");
      return {code,pending:p.has(code),current:now,previous:before,change};
    });
  }

  function metrics(group) {
    let confirm=String(group.count);
    if (group.previous_count !== null && (period.value === "complete" || group.previous_count !== group.count))
      confirm=group.previous_count+" → "+group.count;
    else if (group.added && group.removed) confirm+=" · +"+group.added+" −"+group.removed;
    return '<span class="industry-group-count pullback-metric">Pending <strong>'+group.pending_count
      +'</strong></span><span class="industry-group-count pullback-metric">Confirm <strong>'+esc(confirm)+'</strong></span>';
  }
  function selectedStock(code) {
    active().stock=code;
    stockBody.querySelectorAll("tr[data-code]").forEach(row=>{
      const selected=row.dataset.code===code;
      row.classList.toggle("selected",selected);
      row.setAttribute("aria-selected",String(selected));
    });
  }
  function selectedIndustry(code) {
    active().industry=code;
    views.updateIndustrySelection(panel,code);
  }
  // Use one classification system for the entire display, including Stock.
  // During loading or a total classification outage, frozen facts remain usable.
  function classification(view, universe) {
    const provider=window.BFIndustryRS;
    const status=provider?.status?.();
    const industryFor=code=>provider?.industryForCode?.(code)||"Unclassified";
    const fallback=!provider||status==="loading"||
      (status==="error"&&!universe.some(row=>industryFor(row.code)!=="Unclassified"));
    if (!fallback) return {provider,industryFor,fallback:false};
    const frozen=new Map(Object.entries(view.snapshot_industries));
    const snapshotFor=code=>frozen.get(code)||"Unclassified";
    return {provider:{industryForCode:snapshotFor,industryRS:()=>null},
      industryFor:snapshotFor,fallback:true};
  }
  function render() {
    if (!snapshot) return;
    if (renderedPeriod) views.rememberScroll(panel,state);
    const kind=period.value, view=snapshot[kind], prefs=active();
    const changed=renderedPeriod!==kind;
    state.viewScroll=prefs.scroll;
    renderedPeriod=kind;
    table.refreshReferenceInfo(panel);
    syncSort();
    date.textContent=view.comparison_date && view.date
      ? view.comparison_date+" → "+view.date : view.date||"";
    if (view.baseline_date) date.textContent+=" · Pending baseline "+view.baseline_date;
    const universe=view.available?membership(view,kind):[];
    const {provider,industryFor,fallback}=classification(view,universe);
    state.expandedIndustries=fallback?prefs.snapshotExpanded:prefs.expanded;
    if (fallback && universe.length) {
      const info=panel.querySelector("[data-secondary-rs-info]");
      info.textContent+=" · Snapshot industries";
      info.title+=" Industry classification uses the frozen snapshot; no rs-log industry rank is assigned.";
    }
    const stocks=universe.filter(row=>row.current||row.previous)
      .sort((a,b)=>Number(b.current)-Number(a.current)||a.code.localeCompare(b.code));
    const empty=view.available?"No Confirm events":"Comparison unavailable";
    const ordered=table.order(stocks,prefs.sort,(row,field)=>({
      code:row.code,rs:table.rsValue(row.code),change:changeLabels[row.change]||"",industry:industryFor(row.code)
    })[field]);
    stockBody.innerHTML=ordered.length?ordered.map(row=>'<tr data-code="'+esc(row.code)+'">'
      +'<td>'+esc(row.code)+'</td><td>'+esc(table.rsDisplay(row.code))+'</td><td>'+esc(changeLabels[row.change]||"—")
      +'</td><td title="'+esc(industryFor(row.code))+'">'+esc(industryFor(row.code))+'</td></tr>').join("")
      : '<tr><td colspan="4" class="watch-empty-selected">'+empty+'</td></tr>';
    if (!stocks.some(row=>row.code===prefs.stock)) prefs.stock=null;
    selectedStock(prefs.stock);

    const groups=views.groupRows(universe,group=>{
      const rows=group.rows;
      return {...group,pending_count:rows.filter(row=>row.pending).length,
        count:rows.filter(row=>row.current).length,
        previous_count:view.members.previous===null?null:rows.filter(row=>row.previous).length,
        added:rows.filter(row=>row.change==="added").length,removed:rows.filter(row=>row.change==="removed").length,
        rows:rows.filter(row=>row.current||row.previous)};
    },provider).filter(group=>allPending.checked||group.count||group.previous_count);
    const industryRows=groups.flatMap(group=>group.rows);
    if (!industryRows.some(row=>row.code===prefs.industry)) prefs.industry=null;
    views.replaceIndustry(panel,views.industryHtml({groups,expanded:state.expandedIndustries,
      columns:["Code","RS","Change"],metricsHtml:metrics,emptyText:empty,emptyGroupText:"No Confirm events",
      label:"Pullback industries",...(fallback?{loading:false}:views.referencePresentation(universe.length>0)),
      rowHtml:row=>'<tr data-code="'+esc(row.code)+'"><td>'+esc(row.code)+'</td><td>'
        +esc(views.rsText(views.stockRS(row.code)))+'</td><td>'+esc(changeLabels[row.change]||"—")+'</td></tr>'
    }),state,code=>selectedIndustry(active().industry===code?null:code),()=>active().industry);
    selectedIndustry(prefs.industry);
    if (changed) views.applyView(panel,state);
  }
  stockBody.addEventListener("click",event=>{
    const row=event.target.closest("tr[data-code]");
    if (row) selectedStock(active().stock===row.dataset.code?null:row.dataset.code);
  });
  stockShell.addEventListener("keydown",event=>{
    if (event.key!=="ArrowDown" && event.key!=="ArrowUp") return;
    const rows=[...stockBody.querySelectorAll("tr[data-code]")];
    if (!rows.length) return;
    event.preventDefault();
    const current=rows.findIndex(row=>row.dataset.code===active().stock);
    const index=current<0?(event.key==="ArrowDown"?0:rows.length-1)
      :Math.max(0,Math.min(rows.length-1,current+(event.key==="ArrowDown"?1:-1)));
    const target=rows[index];
    selectedStock(target.dataset.code);
    target.scrollIntoView({block:"nearest"});
  });
  views.mountToggle(panel,state);
  period.addEventListener("change",render);
  allPending.addEventListener("change",render);
  document.getElementById("app").addEventListener("bf-rs-updated",render);
  window.BFDashboardData.initializeOnShow([panel],()=>window.BFDashboardData.loadPullback(payload=>{
    snapshot=payload;
    period.options[1].disabled=!payload.midweek.available&&!payload.midweek.date;
    period.value=payload.default_period==="midweek"&&!period.options[1].disabled?"midweek":"complete";
    render();
  }),()=>{
    stockBody.innerHTML='<tr><td colspan="4">Comparison unavailable</td></tr>';
    panel.querySelector("[data-industry-list]").textContent="Comparison unavailable";
  });
})();
