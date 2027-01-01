(() => {
  "use strict";
  const panel = document.getElementById("overview");
  const views = window.BFReviewViews;
  const data = window.BFDashboardData;
  const pool = window.BFPoolFacts;
  const watch = window.BFWatchFacts;
  const rs = window.BFIndustryRS;
  const state = views.createState("INDUSTRY");
  const caption = document.getElementById("overview-date");
  const hint = document.getElementById("overview-hint");
  const escape = value => String(value ?? "—").replaceAll("&","&amp;").replaceAll("<","&lt;")
    .replaceAll(">","&gt;").replaceAll('"',"&quot;");
  const focus = document.getElementById("overview-focus");
  const modes = new Map(["breakout","repair"].map(key=>[key,{
    focused:true, selected:null, positions:new Map()
  }]));
  let model, mode="breakout";
  const current=()=>modes.get(mode);
  const list=()=>panel.querySelector("[data-industry-list]");

  // Only join facts from the same trading date. Absence of a source is
  // distinct from a valid empty result. A symbol can belong to many views.
  function collect(snapshot, pullback, history) {
    const mid = snapshot.default_period === "MIDWEEK" && snapshot.meta.midweek_available;
    const period = mid ? "midweek" : "complete";
    const date = mid ? snapshot.meta.midweek_snapshot_date : snapshot.meta.complete_snapshot_date;
    if (!date) throw new Error("Missing Pool date");
    const comparison = Boolean(mid && snapshot.meta.midweek_baseline_available &&
      snapshot.meta.review_comparison_basis!=="UNAVAILABLE");
    const stocks = new Map();
    function get(code) {
      if (!stocks.has(code)) stocks.set(code,{code});
      return stocks.get(code);
    }
    for (const row of snapshot.views[mid ? "midweek" : "weekend"].rows) {
      const stock = get(row.code);
      // Missing price data belongs to the fixed weekend reference only.
      const missing = row.review_data_available === false;
      const active = pool.isSignalActive(row);
      const a = !missing && active && (!mid || !snapshot.meta.midweek_baseline_available || pool.bool(row.review_a_active))
        ? pool.contextStatus(row,"A") : null;
      const b = mid && active && pool.bool(row.review_b_active) ? pool.contextStatus(row,"B") : null;
      stock.near = !missing && pool.isNearBreakout(row);
      stock.action = [a,b].includes("ACTIONABLE");
      stock.unconfirmed = !stock.action && [a,b].includes("UNCONFIRMED");
      // Carry the same status into the Pool projection even if its saved
      // filters happen to match the other buy point for the same ticker.
      stock.poolStatus = stock.near ? "NEAR_BREAKOUT" : stock.action ? "ACTIONABLE"
        : stock.unconfirmed ? "UNCONFIRMED" : [a,b].includes("EXTENDED") ? "EXTENDED" : a || b;
      if (stock.poolStatus) {
        const source = stock.near ? "WATCH" : a===stock.poolStatus ? "A" : "B";
        stock.reference=source;
        stock.distance = pool.contextDistance(row,source);
      }
      if (comparison && stock.unconfirmed) {
        const weekend=pool.bool(row.review_a_active);
        const midweek=pool.bool(row.review_b_active);
        stock.added=midweek && !weekend;
        stock.origin=stock.added ? "本周新增" : midweek ? "两期均有买点" : "周末延续";
      }
      stock.pool = stock.near ? "临近突破" : stock.action ? "可操作" : stock.unconfirmed ? "未确认"
        : [a,b].includes("EXTENDED") ? "已超区间" : [a,b].includes("BELOW_TRIGGER") ? "触发价下"
        : missing ? "缺数据" : row.review_membership === "OUT" ? "已离池" : "跟踪中";
      if (missing && b) stock.note = "周末缺数据，显示周中状态";
      else if (stock.unconfirmed) stock.note = "已触发，尚未通过突破确认";
      if (row.review_membership === "OUT") stock.out = true;
    }
    const available = {};
    for (const [field,view] of [["daily",pullback?.daily?.[period]],["weekly",pullback?.[period]]]) {
      available[field] = Boolean(view?.available && view.date === date);
      if (!available[field]) continue;
      for (const code of view.members.pending) {
        const stock = get(code);
        stock[field] = "待确认";
        if (field==="daily") stock.dailyPending = true;
      }
      for (const code of view.members.current) {
        const stock=get(code);
        stock[field]="已确认";
        if (field==="daily") stock.confirmDate=view.facts?.[code]?.confirm?.confirm_date;
      }
    }
    available.exit = Boolean(history?.available && (!mid || !history.midweek_fallback) && history.dates[period] === date);
    if (available.exit) {
      const week = watch.week(date);
      for (const row of history[period]) {
        if (row.phase === "TREND_ENDED") continue;
        const stock = get(row.code);
        if (watch.focusEvent(row,"CEILING_RECLAIMED",week)) stock.reclaimed = true;
        if (watch.focusEvent(row,"PENDING_CONFIRMED",week)) stock.recovered = true;
        stock.exit = stock.reclaimed && stock.recovered ? "确认并收复" : stock.reclaimed ? "收复上沿" : stock.recovered ? "回撤确认" : "观察中";
      }
    }
    const structure = history?.structure;
    available.structure = ["AVAILABLE","EMPTY"].includes(structure?.status) && structure.meta?.snapshot_date === date;
    if (available.structure) {
      for (const row of structure.rows.filter(r=>r.default_visible)) {
        const stock = get(row.code);
        stock.setup = row.state === "AWAITING_BREAKOUT";
        if (stock.setup && !stock.poolStatus && Number.isFinite(row.vs_ceiling_pct)) {
          stock.distance=row.vs_ceiling_pct;
          stock.note="距参考价按结构上沿计算";
        }
        stock.structure = stock.setup ? "临近突破" : watch.structureLabels[row.state];
      }
    }
    return {date,mid,comparison,available,rows:[...stocks.values()]};
  }

  panel.addEventListener("click",event=>{
    const button=event.target.closest("[data-industry]");
    if (!button || button.getAttribute("aria-expanded")!=="false") return;
    for (const prefs of modes.values()) {
      if (prefs.selected && (rs.industryForCode(prefs.selected)||"Unclassified")===button.dataset.industry)
        prefs.selected=null;
    }
  });

  function select(code) {
    current().selected = current().selected === code ? null : code;
    showSelection();
  }

  function showSelection() {
    const code = current().selected;
    views.updateIndustrySelection(panel,code);
    const detail = panel.querySelector("tr.selected[data-code]");
    if (!detail) return;
    if (detail.closest(".industry-group-body")?.hidden) {
      current().selected=null;
      views.updateIndustrySelection(panel,null);
      return;
    }
    detail.setAttribute("aria-expanded","true");
    const r = model.rows.find(row=>row.code===code);
    const line = detail.parentElement.insertRow(detail.sectionRowIndex+1);
    line.className = "industry-detail-row";
    const cell = line.insertCell();
    cell.colSpan = detail.cells.length;
    const parts = [["Pool",r.pool && r.pool+(r.out && r.pool!=="已离池"?" · 已离池":""),r.poolStatus?"pool":null],["日线",r.daily,"pullback","daily"],
      ["日线",r.dailyPending && r.daily==="已确认" ? "待确认" : null,"pullback","daily"],
      ["周线",r.weekly,"pullback","weekly"],["离池观察",r.exit,"exit"],["结构",r.structure,"structure"]];
    for (const [label,value,target,frame] of parts) {
      if (!value) continue;
      const item=document.createElement(target?"button":"span");
      item.textContent=label+" · "+value+(target?" ›":"");
      if (target) item.addEventListener("click",()=>window.BFNavigation.inspect(target,
        {code,industry:rs.industryForCode(code),reference:r.reference,mid:model.mid,frame,poolStatus:r.poolStatus,pending:value==="待确认"}));
      cell.append(item);
    }
    if (r.origin) cell.append(document.createTextNode(" "+r.origin+" · "));
    if (r.confirmDate) cell.append(document.createTextNode(" 日线确认 "+r.confirmDate+" "));
    if (r.note) cell.append(document.createTextNode(r.note));
    if (r.dailyPending && r.daily==="已确认") cell.append(document.createTextNode("本周有确认，当前另有待确认记录"));
  }

  function render() {
    if (!model) return;
    const {rows,available,date,mid} = model;
    const repair = mode==="repair";
    const relevant = rows.filter(r=>repair ? r.daily || r.weekly || r.exit : r.pool || r.structure);
    const signals = relevant.filter(r=>repair
      ? r.daily==="已确认" || r.weekly==="已确认" || r.reclaimed || r.recovered
      : r.near || r.setup || r.unconfirmed || r.action);
    const visible = current().focused ? signals : relevant;
    const hits=new Set(signals);
    const groups = views.groupRows(relevant,g=>{
      const matched=g.rows.filter(r=>hits.has(r));
      return {...g,total:g.rows.length,hits:matched.length,rows:current().focused?matched:g.rows};
    }).filter(g=>g.rows.length);
    const missing = Object.entries(repair ? {daily:"日线",weekly:"周线",exit:"离池观察"} : {structure:"结构观察"})
      .filter(([key])=>!available[key]).map(([,label])=>label);
    const source = rs.sourceDate();
    const unavailable=repair && missing.length===3;
    const incomplete=missing.length>0;
    caption.textContent = date+" · "+(mid?"周中快照":"完整周")+(unavailable?" · 数据不可用":(incomplete?" · 部分数据":"")+" · 命中 "+signals.length+" / 跟踪 "+relevant.length+" 只")
      +(source && source!==date?" · 相对强度参考 "+source:"")
      +(missing.length?" · 缺少同日数据："+missing.join("、"):"");
    hint.textContent = "命中/跟踪按本页可用来源去重，点击按比例排序。跟踪为筛选前集合，非全行业。"
      +(repair?"日线、周线和离池修复可能重叠。":"临近合并 Pool 与结构观察。"+
        (model.comparison?"其中新增仅计未确认中只有周中买点的股票。":""))
      +(!repair && !available.structure?"结构缺失，仅统计 Pool。":"");
    if (retryNeeded) {
      const retry=document.createElement("button");
      retry.textContent="重试加载";
      retry.addEventListener("click",retryMissing);
      caption.append(" ",retry);
    }
    const count = (field,test) => g => available[field]===false ? null : g.rows.filter(test).length;
    const metric=(label,source,test)=>[label,count(source,test),null,true];
    const metrics = repair ? [
      metric("日线确认","daily",r=>r.daily==="已确认"),
      metric("周线确认","weekly",r=>r.weekly==="已确认"),
      metric("离池修复","exit",r=>r.reclaimed || r.recovered)
    ] : [
      metric("临近突破","pool",r=>r.near || r.setup),metric("未确认","pool",r=>r.unconfirmed),metric("可操作","pool",r=>r.action)
    ];
    metrics.unshift(["命中/跟踪",g=>g.hits/g.total,(_,g)=>g.hits+"/"+g.total]);
    if (!repair && model.comparison)
      metrics.splice(3,0,metric("其中新增","pool",r=>r.added));
    const columns=["股票","相对强度","突破状态","距参考价","日线回撤","周线回撤",repair?"离池观察":"结构观察"];
    const values=r=>[r.code,views.stockRS(r.code),r.pool,r.distance,r.daily,r.weekly,repair?r.exit:r.structure];
    const html = views.industryHtml({groups,columns,values,metrics,scope:mode,
      emptyText:unavailable?"缺少同日数据，无法判断本期信号。":incomplete?"可用来源暂无匹配记录，其余来源缺少同日数据。":relevant.length?"本期暂无对应信号，取消「仅看信号股」可查看跟踪股票。":"本期没有可展示的跟踪股票，请核对快照日期。",
      expanded:state.expandedIndustries, ...views.referencePresentation(rows.length>0),
      rowHtml:r=>{
        const events=["临近突破","未确认","可操作","已确认","收复上沿","回撤确认","确认并收复"];
        const display=values(r);
        if (r.distance!=null) display[3]=(r.distance>0?"+":"")+r.distance.toFixed(2)+"%";
        const cells=display.map((v,i)=>`<td data-label="${columns[i].slice(0,2)}"${i>1 && events.includes(v)?" data-event":""}>${escape(v)}${i===2 && r.origin?"<small>"+escape(r.origin)+"</small>":""}</td>`);
        return `<tr data-code="${escape(r.code)}">${cells.join("")}</tr>`;
      }
    });
    views.replaceIndustry(panel,html,state,select,()=>current().selected);
    showSelection();
  }

  function changeView(next,focused) {
    current().positions.set(current().focused,list().scrollTop);
    mode=next;
    current().focused=focused;
    focus.checked=focused;
    for(const tab of panel.querySelectorAll("[data-summary]")) tab.setAttribute("aria-pressed",String(tab.dataset.summary===mode));
    render();
    list().scrollTop=current().positions.get(focused)??0;
  }
  focus.addEventListener("change",()=>changeView(mode,focus.checked));
  panel.querySelectorAll("[data-summary]").forEach(button=>button.addEventListener("click",()=>{
    const next=button.dataset.summary;
    if (next!==mode) changeView(next,modes.get(next).focused);
  }));
  document.getElementById("app").addEventListener("bf-rs-updated",render);
  let retryNeeded=false, pending=null;
  function refresh() {
    if (pending) return pending;
    const accept=()=>{};
    pending=Promise.all([data.loadPool(accept),data.loadPullback(accept).catch(()=>null),
      data.loadWatch(accept).catch(()=>null)]).then(snapshots=>{
      retryNeeded=snapshots.slice(1).includes(null);
      model=collect(...snapshots);
      render();
    }).finally(()=>{pending=null;});
    return pending;
  }
  function retryMissing() {
    if (retryNeeded) refresh().catch(()=>{caption.textContent="加载失败，请切换页面后重试。";});
  }
  panel.addEventListener("bf-view-shown",retryMissing);
  data.initializeOnShow([panel],refresh,()=>{ caption.textContent="无法加载行业快照，请切换页面后重试。"; });
})();
