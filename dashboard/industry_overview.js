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
      for (const code of view.members.current) get(code)[field] = "已确认";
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
        stock.structure = stock.setup ? "临近突破" : watch.structureLabels[row.state];
      }
    }
    return {date,mid,available,rows:[...stocks.values()]};
  }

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
        {code,mid:model.mid,frame,poolStatus:r.poolStatus,pending:value==="待确认"}));
      cell.append(item);
    }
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
    const groups = views.groupRows(visible);
    const missing = Object.entries(repair ? {daily:"日线",weekly:"周线",exit:"离池观察"} : {})
      .filter(([key])=>!available[key]).map(([,label])=>label);
    const source = rs.sourceDate();
    caption.textContent = date+" · "+(mid?"周中快照":"完整周")+" · 显示 "+visible.length+" / "+relevant.length+" 只"
      +(source && source!==date?" · 相对强度参考 "+source:"")
      +(missing.length?" · 缺少同日数据："+missing.join("、"):"");
    hint.textContent = repair
      ? "离池修复含回撤确认或收复上沿。各列按股票去重，点击行业查看个股。"
      : (available.structure ? "临近突破合并 Pool 和结构观察，按股票去重。" : "临近突破仅统计 Pool，结构数据缺失。")
        +"点击表头排序，点击行业查看个股。";
    const count = (field,test) => g => available[field]===false ? null : g.rows.filter(test).length;
    const metric=(label,source,test)=>[label,count(source,test),null,true];
    const metrics = repair ? [
      metric("日线确认","daily",r=>r.daily==="已确认"),
      metric("周线确认","weekly",r=>r.weekly==="已确认"),
      metric("离池修复","exit",r=>r.reclaimed || r.recovered)
    ] : [
      metric("临近突破","pool",r=>r.near || r.setup),metric("未确认","pool",r=>r.unconfirmed),metric("可操作","pool",r=>r.action)
    ];
    const columns = repair ? ["股票","相对强度","日线回撤","周线回撤","离池观察"]
      : ["股票","相对强度","突破状态","结构观察"];
    const values = r=>[r.code,views.stockRS(r.code),...(repair?[r.daily,r.weekly,r.exit]:[r.pool,r.structure])];
    const html = views.industryHtml({groups,columns,values,metrics,scope:mode,
      emptyText:relevant.length?"本期暂无对应信号，取消「仅看信号股」可查看跟踪股票。":"本期没有可展示的跟踪股票，请核对快照日期。",
      expanded:state.expandedIndustries, ...views.referencePresentation(rows.length>0),
      rowHtml:r=>{
        const events=["临近突破","未确认","可操作","已确认","收复上沿","回撤确认","确认并收复"];
        const cells=values(r).map((v,i)=>`<td${i>1 && events.includes(v)?" data-event":""}>${escape(v)}</td>`);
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
  data.initializeOnShow([panel],async()=>{
    const accept=()=>{};
    const snapshots=await Promise.all([data.loadPool(accept),data.loadPullback(accept).catch(()=>null),
      data.loadWatch(accept).catch(()=>null)]);
    model=collect(...snapshots);
    render();
  },()=>{ caption.textContent="无法加载行业快照，请切换页面后重试。"; });
})();
