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
  let model, selected = null, repair = false;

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
      const statuses = new Set();
      if (row.review_data_available === false) {
        stock.pool = "缺数据";
        continue;
      }
      if (pool.isNearBreakout(row)) stock.near = true;
      if (pool.isSignalActive(row)) {
        if (!mid || !snapshot.meta.midweek_baseline_available || pool.bool(row.review_a_active))
          statuses.add(pool.contextStatus(row,"A"));
        if (mid && pool.bool(row.review_b_active)) statuses.add(pool.contextStatus(row,"B"));
      }
      stock.action = statuses.has("ACTIONABLE");
      stock.inspectPool = pool.isSignalActive(row) || stock.near;
      stock.pool = stock.near ? "临近突破" : stock.action ? "可操作" :
        statuses.has("UNCONFIRMED") ? "未确认" : statuses.has("EXTENDED") ? "已超区间" :
        statuses.has("BELOW_TRIGGER") ? "触发价下" : row.review_membership === "OUT" ? "已离池" : "跟踪中";
    }
    const available = {};
    for (const [field,view] of [["daily",pullback?.daily?.[period]],["weekly",pullback?.[period]]]) {
      available[field] = Boolean(view?.available && view.date === date);
      if (!available[field]) continue;
      for (const code of view.members.pending) get(code)[field] = "待确认";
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
        stock.exit = stock.reclaimed ? "收复上沿" : stock.recovered ? "回撤确认" : "观察中";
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
    selected = selected === code ? null : code;
    views.updateIndustrySelection(panel,selected);
    const detail = panel.querySelector("tr.selected[data-code]");
    if (!detail) return;
    const r = model.rows.find(row=>row.code===code);
    const line = detail.parentElement.insertRow(detail.sectionRowIndex+1);
    line.className = "industry-detail-row";
    const cell = line.insertCell();
    cell.colSpan = detail.cells.length;
    const parts = [["Pool",r.pool,r.inspectPool?"pool":null],["日线",r.daily,"pullback","daily"],
      ["周线",r.weekly,"pullback","weekly"],["离池观察",r.exit,"exit"],["结构",r.structure,"structure"]];
    for (const [label,value,target,frame] of parts) {
      if (!value) continue;
      const item=document.createElement(target?"button":"span");
      item.textContent=label+" · "+value+(target?" ›":"");
      if (target) item.addEventListener("click",()=>window.BFNavigation.inspect(target,
        {code,mid:model.mid,frame,pending:value==="待确认"}));
      cell.append(item);
    }
  }

  function render() {
    if (!model) return;
    const {rows,available,date,mid} = model;
    const groups = views.groupRows(rows);
    const missing = Object.entries({daily:"日线",weekly:"周线",exit:"离池观察",structure:"结构"})
      .filter(([key])=>!available[key]).map(([,label])=>label);
    const source = rs.sourceDate();
    caption.textContent = date+" · "+(mid?"周中快照":"完整周")+" · "+rows.length+" 只跟踪股票"
      +(source && source!==date?" · 相对强度参考 "+source:"")
      +(missing.length?" · 缺少同日数据："+missing.join("、"):"");
    hint.textContent = repair ? "日线、周线按回撤确认计数，收复上沿来自离池观察。点击行业查看个股。"
      : "点击表头排序，展开行业后点股票查看来源。跟踪数跨策略去重，临近突破和可操作来自 Pool。";
    const count = (field,test) => g => available[field]===false ? null : g.rows.filter(test).length;
    const metric=(label,source,test)=>[label,count(source,test),null,true];
    const metrics = repair ? [
      metric("日线确认","daily",r=>r.daily==="已确认"),
      metric("周线确认","weekly",r=>r.weekly==="已确认"),
      metric("收复上沿","exit",r=>r.reclaimed)
    ] : [
      ["跟踪数",g=>g.rows.length],metric("临近突破","pool",r=>r.near),metric("可操作","pool",r=>r.action)
    ];
    const columns = repair ? ["股票","相对强度","日线回撤","周线回撤","离池观察"]
      : ["股票","相对强度","突破状态","结构观察"];
    const values = r=>[r.code,views.stockRS(r.code),...(repair?[r.daily,r.weekly,r.exit]:[r.pool,r.structure])];
    const html = views.industryHtml({groups,columns,values,metrics,scope:repair?"repair":"breakout",
      expanded:state.expandedIndustries, ...views.referencePresentation(rows.length>0),
      rowHtml:r=>{
        const events=["临近突破","可操作","已确认","收复上沿"];
        const cells=values(r).map((v,i)=>`<td${i>1 && events.includes(v)?" data-event":""}>${escape(v)}</td>`);
        return `<tr data-code="${escape(r.code)}">${cells.join("")}</tr>`;
      }
    });
    views.replaceIndustry(panel,html,state,select,()=>selected);
    if (selected) { const prior=selected; selected=null; select(prior); }
  }

  panel.querySelectorAll("[data-summary]").forEach(button=>button.addEventListener("click",()=>{
    repair=button.dataset.summary==="repair";
    for(const tab of panel.querySelectorAll("[data-summary]")) tab.setAttribute("aria-pressed",String(tab===button));
    render();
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
