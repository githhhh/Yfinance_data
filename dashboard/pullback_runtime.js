(() => {
  "use strict";
  const panel = document.querySelector("[data-dashboard-view='pullback']");
  const period = panel.querySelector("[data-pullback-period]");
  const reset = panel.querySelector("[data-pullback-reset]");
  const date = panel.querySelector("[data-pullback-date]");
  const stockBody = panel.querySelector("[data-pullback-rows]");
  const stockShell = panel.querySelector("[data-view-stock]");
  const table = window.BFSecondaryTable;
  const views = window.BFReviewViews;
  const state = views.createState("INDUSTRY");
  let frame="weekly", status="confirm", syncSort;
  const modes = {daily:"STOCK",weekly:"INDUSTRY"};
  const statuses = {daily:"confirm",weekly:"confirm"};
  const prefsByKey = new Map();
  const key = () => [frame,period.value,status].join("/");
  function active(){
    if(!prefsByKey.has(key()))prefsByKey.set(key(),{
      expanded:new Set(),snapshotExpanded:new Set(),sort:null,stock:null,industry:null,scroll:{STOCK:0,INDUSTRY:0}
    });
    return prefsByKey.get(key());
  }
  let snapshot, renderedPeriod;
  const esc = value => String(value ?? "").replaceAll("&","&amp;").replaceAll("<","&lt;")
    .replaceAll(">","&gt;").replaceAll('"',"&quot;").replaceAll("'","&#039;");
  const changeLabels = {added:"Added",removed:"Removed",previous_week:"Prior week",
    current_week:"This week",both_weeks:"Both weeks"};
  // Use frozen code membership, not historical sector/industry labels, for all
  // event comparisons. Reclassification changes only the display grouping.
  function membership(view, kind) {
    const {pending,current} = view.members;
    const previous=frame==="weekly"?view.members.previous:null;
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
    active().stock=code; showDetail();
    stockBody.querySelectorAll("tr[data-code]").forEach(row=>{
      const selected=row.dataset.code===code;
      row.classList.toggle("selected",selected);
      row.setAttribute("aria-selected",String(selected));
    });
  }
  function selectedIndustry(code) {
    active().industry=code; showDetail();
    views.updateIndustrySelection(panel,code);
  }
  // Use one classification system for the entire display, including Stock.
  // During loading or a total classification outage, frozen facts remain usable.
  function classification(view, universe) {
    if (frame==="daily") {
      const industryFor=code=>view.snapshot_industries?.[code]||"Unclassified";
      const industryRS=name=>view.industry_rs?.[name]??null;
      return {provider:{industryForCode:industryFor,industryRS},industryFor,fallback:false};
    }
    const provider=window.BFIndustryRS;
    const status=provider?.status?.();
    const industryFor=code=>provider?.industryForCode?.(code)||"Unclassified";
    const fallback=!provider||status==="loading"||
      (status==="error"&&!universe.some(row=>industryFor(row.code)!=="Unclassified"));
    if (!fallback) return {provider,industryFor,fallback:false};
    const frozen=new Map(Object.entries(view.snapshot_industries || {}));
    const snapshotFor=code=>frozen.get(code)||"Unclassified";
    return {provider:{industryForCode:snapshotFor,industryRS:()=>null},
      industryFor:snapshotFor,fallback:true};
  }
  const pct = v => v == null ? "—" : (v>0?"+":"")+v.toFixed(2)+"%";
  const detail = panel.querySelector("[data-pb-detail]");
  let details = new Map();
  function showDetail() {
    const code = state.view==="STOCK" ? active().stock : active().industry;
    detail.textContent = details.get(code) || "";
    detail.hidden = !detail.textContent;
  }
  function render() {
    if (!snapshot) return;
    if (renderedPeriod) views.rememberScroll(panel,state);
    const kind=period.value, daily=frame==="daily", waiting=status==="pending";
    const weekly=snapshot[kind], view=daily?snapshot.daily?.[kind]:weekly;
    const prefs=active(), changed=renderedPeriod!==key();
    state.viewScroll=prefs.scroll;
    renderedPeriod=key();
    const available=view?.available;
    const universe=available?membership(view,kind):[];
    for(const b of panel.querySelectorAll("[data-frame]"))
      b.setAttribute("aria-pressed",String(b.dataset.frame===frame));
    for(const b of panel.querySelectorAll("[data-status]")){
      const pending=b.dataset.status==="pending";
      b.setAttribute("aria-pressed",String(b.dataset.status===status));
      b.textContent=(pending?"Pending":"Confirm")+" "+(available?view.members[pending?"pending":"current"].length:"—");
    }
    table.refreshReferenceInfo(panel);
    const info=panel.querySelector("[data-secondary-rs-info]");
    if(daily){
      info.textContent=available?"RS · "+view.date+(view.missing?" · No data "+view.missing:""):"Daily unavailable";
      info.title="Snapshot RS. Ratings below 85 can remain until week-end.";
    }
    date.textContent=view?.comparison_date ? view.comparison_date+" → "+view.date : view?.date||weekly.date||"";
    if (view?.baseline_date) date.textContent+=" · Pending baseline "+view.baseline_date;
    const {provider,industryFor,fallback}=classification(view||{},universe);
    state.expandedIndustries=fallback?prefs.snapshotExpanded:prefs.expanded;
    if (fallback && universe.length) info.textContent+=" · Snapshot industries";

    const rating=code=>daily?view?.facts?.[code]?.rs??null:table.rsValue(code);
    const line=code=>snapshot.lines?.[kind]?.[code];
    const facts=code=>view?.facts?.[code]?.[status];
    const columns=[
      ["code","Code"],["rs","RS"],["line","RS 52W","Distance from the prior 52-week RS Line high vs. SPX."],
      ...(daily?[["gain","Gain","Price advance from the prior low to the swing high."],
        ["depth","Depth","Maximum decline from the swing high."],["dry","Dry",views.dryScoreHelp],
        waiting?["to_trigger","To trigger"]:["confirm_date","Confirm"]]:
        [...(waiting?[]:[["change","Change"]]),["industry","Industry"]])
    ];
    const cell=(row,field)=>{
      const c=row.code, f=facts(c), l=line(c);
      switch(field){
        case "code": return c;
        case "rs": return views.rsText(rating(c));
        case "line": return !l?"—":l.age===0?"HIGH":pct(l.distance)+(l.age?" · "+l.age+"D":"");
        case "change": return changeLabels[row.change]||"—";
        case "industry": return industryFor(c);
        case "dry": return views.dryScoreText(f?.dry);
        case "depth": return f?pct(f.depth)+" · "+f.length+"D":"—";
        case "confirm_date": return f?f.confirm_date.slice(5).replace("-","/"):"—";
        default: return pct(f?.[field]);
      }
    };
    const rowHtml=(row,cols)=>'<tr data-code="'+esc(row.code)+'">'+cols.map(([k])=>
      '<td class="pb-'+k+(k==="line"&&line(row.code)?.age===0?" pb-high":"")+'">'+esc(cell(row,k))+'</td>').join("")+'</tr>';
    const visible=row=>waiting?row.pending:row.current||row.previous;
    const stocks=universe.filter(visible);
    details=new Map(stocks.map(row=>{
      const c=row.code, f=facts(c);
      return [c,[c,industryFor(c),...columns.slice(2).filter(([k])=>k!=="industry").map(([k,label])=>label+" "+cell(row,k)),
        ...(f?["Rise "+f.start_date+" → "+f.high_date,"Peak close "+f.peak_date,"Trigger "+f.trigger.toFixed(2)]:[])
      ].join("  ·  ")];
    }));
    stocks.sort((a,b)=>Number(b.current&&!waiting)-Number(a.current&&!waiting)
      || (daily?String(facts(b.code)?.confirm_date||"").localeCompare(facts(a.code)?.confirm_date||"")
        || (rating(b.code)??-1)-(rating(a.code)??-1):0) || a.code.localeCompare(b.code));
    const ordered=table.order(stocks,prefs.sort,(row,k)=>{
      if(k==="rs") return rating(row.code);
      if(k==="line") return line(row.code)?.distance;
      return daily&&k!=="code"?facts(row.code)?.[k]:cell(row,k);
    });
    const empty=available?(waiting?"No Pending stocks":"No Confirm events"):"Comparison unavailable";
    if(changed){
      stockShell.querySelector("thead tr").innerHTML=columns.map(([k,label,title])=>
        '<th class="pb-'+k+'" title="'+esc(title||label)+'" data-secondary-sort="'+k+'">'+label+'</th>').join("");
      syncSort=table.attach(stockShell,()=>active().sort,v=>{active().sort=v;},render);
    }
    syncSort();
    reset.hidden=!prefs.sort;
    stockBody.innerHTML=ordered.map(r=>rowHtml(r,columns)).join("")||'<tr><td colspan="'+columns.length+'">'+empty+'</td></tr>';
    if(!stocks.some(r=>r.code===prefs.stock))prefs.stock=null;
    selectedStock(prefs.stock);
    const groups=views.groupRows(universe,group=>{
      const rows=group.rows;
      return {...group,pending_count:rows.filter(row=>row.pending).length,
        count:rows.filter(row=>row.current).length,
        previous_count:(daily||view.members.previous===null)?null:rows.filter(row=>row.previous).length,
        added:rows.filter(row=>row.change==="added").length,removed:rows.filter(row=>row.change==="removed").length,
        rows:rows.filter(visible)};
    },provider).filter(g=>g.rows.length);
    if(daily)for(const g of groups)g.rows.sort((a,b)=>(rating(b.code)??-1)-(rating(a.code)??-1)||a.code.localeCompare(b.code));
    if(!groups.some(g=>g.rows.some(r=>r.code===prefs.industry)))prefs.industry=null;
    const inline=columns.filter(([k])=>k!=="industry");
    views.replaceIndustry(panel,views.industryHtml({groups,expanded:state.expandedIndustries,
      columns:inline.map(([,label])=>label),metricsHtml:metrics,emptyText:empty,rating,
      label:"Pullback industries",rowHtml:row=>rowHtml(row,inline)
    }),state,code=>selectedIndustry(active().industry===code?null:code),()=>active().industry);
    selectedIndustry(prefs.industry);
    if(changed)views.applyView(panel,state);
    showDetail();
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
  views.mountToggle(panel,state,showDetail);
  period.addEventListener("change",render);
  reset.addEventListener("click",()=>{ active().sort=null; render(); });
  for(const b of panel.querySelectorAll("[data-frame]")) b.addEventListener("click",()=>{
    if(!snapshot || frame===b.dataset.frame)return;
    views.rememberScroll(panel,state);
    modes[frame]=state.view;
    statuses[frame]=status;
    frame=b.dataset.frame;
    status=statuses[frame];
    state.view=modes[frame];
    renderedPeriod=null;
    render();
  });
  for(const b of panel.querySelectorAll("[data-status]")) b.addEventListener("click",()=>{
    status=b.dataset.status;
    render();
  });
  const guide=panel.querySelector("[data-guide]");
  panel.querySelector("[data-help]").addEventListener("click",e=>{
    guide.hidden=!guide.hidden;
    e.currentTarget.setAttribute("aria-expanded",String(!guide.hidden));
    window.dispatchEvent(new Event("resize"));
  });
  document.getElementById("app").addEventListener("bf-rs-updated",render);
  window.BFDashboardData.initializeOnShow([panel],()=>window.BFDashboardData.loadPullback(payload=>{
    snapshot=payload;
    period.options[1].disabled=!payload.daily?.midweek?.available&&!payload.midweek.available&&!payload.midweek.date;
    period.value=payload.default_period==="midweek"&&!period.options[1].disabled?"midweek":"complete";
    if(payload.daily?.[period.value]?.available){
      frame="daily";
      state.view=modes.daily;
    }
    render();
  }),()=>{
    stockBody.innerHTML='<tr><td colspan="4">Comparison unavailable</td></tr>';
    panel.querySelector("[data-industry-list]").textContent="Comparison unavailable";
  });
})();
