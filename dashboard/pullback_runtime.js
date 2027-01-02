(() => {
  "use strict";
  const panel = document.querySelector("[data-dashboard-view='pullback']");
  const period = panel.querySelector("[data-pullback-period]");
  const date = panel.querySelector("[data-pullback-date]");
  const stockBody = panel.querySelector("[data-pullback-rows]");
  const stockShell = panel.querySelector("[data-view-stock]");
  const table = window.BFSecondaryTable;
  const views = window.BFReviewViews;
  const state = views.createState("INDUSTRY");
  let frame="weekly", status="confirm", syncSort;
  const modes = {daily:"STOCK",weekly:"INDUSTRY"};
  const statuses = {daily:"confirm",weekly:"confirm"};
  let prefsByKey = new Map();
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
    return '<span class="pullback-metric"><span class="metric-prefix">Confirm </span>'+esc(confirm)+'</span>';
  }
  function selectedStock(code) {
    active().stock=code;
    if (state.view==="STOCK") showDetail();
    stockBody.querySelectorAll("tr[data-code]").forEach(row=>{
      const selected=row.dataset.code===code;
      row.classList.toggle("selected",selected);
      row.setAttribute("aria-selected",String(selected));
    });
  }
  function selectedIndustry(code) {
    active().industry=code;
    if (state.view==="INDUSTRY") showDetail();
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
  const shortDate = date => date.slice(5).replace("-","/");
  let details = new Map();
  function lineText(line) {
    return !line?"—":line.age===0?"HIGH":pct(line.distance)+(line.age?" · "+line.age+"D":"");
  }
  function showDetail() {
    const stock = state.view==="STOCK";
    const code = stock ? active().stock : active().industry;
    const item = details.get(code);
    detail.hidden = !details.size || (frame==="weekly" && !stock);
    detail.dataset.frameDetail = frame;
    detail.replaceChildren();
    if (!item || detail.hidden) return;
    const add = (name, text, parent=detail) => {
      const node = document.createElement("span");
      node.className = "pb-detail-"+name;
      node.textContent = text;
      parent.append(node);
      return node;
    };
    add("code",code);
    if (stock) add("industry",item.industry).title = item.industry;
    const f = item.facts;
    if (!f) return;
    const dates = add("dates","");
    add("rise","Rise "+shortDate(f.start_date)+" → "+shortDate(f.high_date),dates);
    if (f.peak_date!==f.high_date) add("peak","Peak Close "+shortDate(f.peak_date),dates);
    add("trigger","Trigger "+f.trigger.toFixed(2));
    const strength=snapshot.lines?.[period.value]?.[code];
    add("mobile",status==="pending" ? "RS 52W "+lineText(strength) : "Confirm "+shortDate(f.confirm_date),dates);
  }
  function render() {
    if (!snapshot) return;
    if (renderedPeriod) views.rememberScroll(panel,state);
    const kind=period.value, daily=frame==="daily", waiting=status==="pending";
    const weekly=snapshot[kind], view=daily?snapshot.daily?.[kind]:weekly;
    const prefs=active(), changed=renderedPeriod!==key();
    state.viewScroll=prefs.scroll;
    renderedPeriod=key();
    panel.dataset.dailyPending=String(daily && waiting);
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
      info.textContent=available?"RS 与行业 · "+view.date+(view.missing?" · No data "+view.missing:""):"Daily unavailable";
      info.title="快照日的 RS 评分。低于 85 的个股仍可能保留至本周结束。";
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
      ["code","Code","股票代码"],["rs","RS","个股相对强度评分"],["line","RS 52W","个股相对标普 500 的强弱线距此前 52 周高点的涨跌幅。"],
      ...(daily?[["gain","Gain","从前期低点到本轮高点的涨幅。"],
        ["depth","Depth","从本轮高点算起的最大回撤及回撤天数。"],["dry","Dry",views.dryScoreHelp],
        waiting?["to_trigger","距确认价","距确认价的涨跌幅"]:["confirm_date","Confirm","本周最近一次确认日期"]]:
        [...(waiting?[]:[["change","Change","与对比期相比的确认状态变化"]]),["industry","Industry","所属行业"]])
    ];
    const cell=(row,field)=>{
      const c=row.code, f=facts(c), l=line(c);
      switch(field){
        case "code": return c;
        case "rs": return views.rsText(rating(c));
        case "line": return lineText(l);
        case "change": return changeLabels[row.change]||"—";
        case "industry": return industryFor(c);
        case "dry": return views.dryScoreText(f?.dry);
        case "depth": return f?pct(f.depth)+" · "+f.length+"D":"—";
        case "confirm_date": return f?shortDate(f.confirm_date):"—";
        default: return pct(f?.[field]);
      }
    };
    const rowHtml=(row,cols)=>'<tr data-code="'+esc(row.code)+'">'+cols.map(([k])=>
      '<td class="pb-'+k+(k==="line"&&line(row.code)?.age===0?" pb-high":"")+'">'+esc(cell(row,k))+'</td>').join("")+'</tr>';
    const visible=row=>waiting?row.pending:row.current||row.previous;
    const stocks=universe.filter(visible);
    details=new Map(stocks.map(({code})=>[code,{industry:industryFor(code),facts:facts(code)}]));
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
      columns:inline.map(([k])=>({code:"股票",rs:"相对强度",line:"强度线距年高",gain:"前涨幅",depth:"回撤",dry:"缩量",to_trigger:"距确认价",confirm_date:"确认日",change:"变化"})[k]),
      scope:key(),emptyText:empty,rating,
      values:r=>inline.map(([k])=>k==="rs"?rating(r.code):k==="line"?line(r.code)?.distance:
        daily&&k!=="code"?facts(r.code)?.[k]:cell(r,k)),
      metrics:[["待确认",g=>g.pending_count,v=>'<span class="pullback-metric"><span class="metric-prefix">Pending </span>'+v+'</span>'],
        ["已确认",g=>g.count,(_,g)=>metrics(g)]],
      label:"Pullback industries",rowHtml:row=>rowHtml(row,inline)
    }),state,code=>selectedIndustry(active().industry===code?null:code),()=>active().industry);
    selectedIndustry(prefs.industry);
    if(changed)views.applyView(panel,state);
  }
  panel.addEventListener("bf-inspect",({detail})=>{
    views.rememberScroll(panel,state);
    const prior={frame,status,period:period.value,view:state.view,prefsByKey,
      modes:{...modes},statuses:{...statuses}};
    prefsByKey=new Map();
    detail.restoreOnLeave(()=>{
      frame=prior.frame;
      status=prior.status;
      period.value=prior.period;
      state.view=prior.view;
      prefsByKey=prior.prefsByKey;
      Object.assign(modes,prior.modes);
      Object.assign(statuses,prior.statuses);
      renderedPeriod=null;
      render();
    });
    period.value=detail.mid?"midweek":"complete";
    frame=detail.frame;
    status=detail.pending?"pending":"confirm";
    state.view="STOCK";
    renderedPeriod=null;
    active().stock=detail.code;
    render();
  });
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
    const bounds=stockShell.getBoundingClientRect();
    const top=stockShell.querySelector("thead th").getBoundingClientRect().bottom;
    const rect=target.getBoundingClientRect();
    if (rect.top<top) stockShell.scrollTop+=rect.top-top;
    else if (rect.bottom>bounds.bottom) stockShell.scrollTop+=rect.bottom-bounds.bottom;
  });
  views.mountToggle(panel,state,showDetail);
  period.addEventListener("change",render);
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
