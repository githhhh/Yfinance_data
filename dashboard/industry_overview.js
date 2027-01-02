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
  const status = document.getElementById("overview-status");
  const escape = value => String(value ?? "—").replaceAll("&","&amp;").replaceAll("<","&lt;")
    .replaceAll(">","&gt;").replaceAll('"',"&quot;");
  let model, selected=null;
  const help={
    Industry:"按完整周 RS 分类，新成员使用当前分类",RS:"最新相对强度，默认降序",
    Stocks:"本周跟踪股票去重数，含周末成员和本期新增",
    Near:"Pool 和 Structure 中临近突破的股票去重数",
    Unconfirmed:"已触发但尚未确认突破",Actionable:"已确认且处于可操作区间",
    Daily:"日线回撤，主表仅计确认",Weekly:"周线回撤，主表仅计确认",
    Recovery:"离池后本周回撤确认或收复上沿，按股票去重",
    WTD:"距完整周收盘的累计涨跌幅。行业取周末固定成员的中位数，排除新增及行情缺失",
    Up:"上涨家数 / 有效可比的周末成员，按上涨比例排序",
    Code:"股票代码，New 表示本期新增，Base 表示仅在周末集合中",
    Breakout:"当前突破状态", "Vs Ref":"距当前突破参考价或结构上沿的涨跌幅",
    Exit:"离池观察状态",Structure:"结构观察状态"
  };
  const guide=document.getElementById("overview-guide");
  const helpButton=document.getElementById("overview-help");
  helpButton.onclick=()=>{
    guide.hidden=!guide.hidden;
    helpButton.setAttribute("aria-expanded",String(!guide.hidden));
    window.dispatchEvent(new Event("resize"));
  };

  // Only join facts from the same trading date. Absence of a source is
  // distinct from a valid empty result. A symbol can belong to many views.
  function collect(snapshot, pullback, history) {
    const mid = snapshot.default_period === "MIDWEEK" && snapshot.meta.midweek_available;
    const period = mid ? "midweek" : "complete";
    const date = mid ? snapshot.meta.midweek_snapshot_date : snapshot.meta.complete_snapshot_date;
    if (!date) throw new Error("Missing Pool date");
    const base=mid && !snapshot.meta.midweek_baseline_available ? null : snapshot.meta.complete_snapshot_date;
    const facts=snapshot.industry;
    const valid=facts?.start===base && facts?.end===date && facts &&
      (!mid || (snapshot.meta.midweek_baseline_available && base<date));
    const stocks = new Map();
    function get(code) {
      if (!stocks.has(code)) stocks.set(code,{code});
      return stocks.get(code);
    }
    if (valid) {
      for (const code of facts.base) get(code).base=true;
      for (const code of facts.current) get(code).current=true;
    } else if (mid && snapshot.meta.midweek_baseline_available && base<date) {
      for (const row of snapshot.views.weekend.rows) get(row.code).base=true;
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
      stock.pool = stock.near ? "Near" : stock.action ? "Actionable" : stock.unconfirmed ? "Unconfirmed"
        : [a,b].includes("EXTENDED") ? "Extended" : [a,b].includes("BELOW_TRIGGER") ? "Below"
        : missing ? "No data" : row.review_membership === "OUT" ? "Out" : "Tracked";
      if (missing && b) stock.note = "Weekend price unavailable";
      else if (stock.unconfirmed) stock.note = "Awaiting breakout confirmation";
      if (row.review_membership === "OUT") stock.out = true;
    }
    const available = {};
    for (const [field,view] of [["daily",pullback?.daily?.[period]],["weekly",pullback?.[period]]]) {
      available[field] = Boolean(view?.available && view.date === date);
      if (!available[field]) continue;
      for (const code of view.members.pending) {
        const stock = get(code);
        stock[field] = "Pending";
        if (field==="daily") stock.dailyPending = true;
      }
      for (const code of view.members.current) {
        const stock=get(code);
        stock[field]="Confirm";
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
        const phase = row.phase==="OBSERVING" ? "Watching" : watch.pathLabel(row,week);
        stock.exit = stock.reclaimed && stock.recovered ? "Both" : stock.reclaimed ? "Reclaimed" : stock.recovered ? "Confirmed" : phase;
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
          stock.note="Ref · Structure ceiling";
        }
        stock.structure = stock.setup ? "Near" : watch.structureLabels[row.state];
      }
    }
    const issues=valid ? facts.issues : mid ? ["Weekend baseline"] : [];
    for (const r of stocks.values()) {
      if (valid && mid) {
        if (Number.isFinite(facts.wtd[r.code])) r.wtd=facts.wtd[r.code];
        if (!issues.some(i=>i.startsWith("Weekend ") && i!=="Weekend RS") && !r.base && r.current) r.tag="New";
        if (r.base && !r.current) r.tag="Base";
      }
    }
    return {date,base,mid,available,issues,rows:[...stocks.values()]};
  }

  function select(code) {
    selected = selected === code ? null : code;
    showSelection();
  }

  function showSelection() {
    const code = selected;
    views.updateIndustrySelection(panel,code);
    const detail = panel.querySelector("tr.selected[data-code]");
    if (!detail) { selected=null; return; }
    if (detail.closest(".industry-group-body")?.hidden) {
      selected=null;
      views.updateIndustrySelection(panel,null);
      return;
    }
    detail.setAttribute("aria-expanded","true");
    const r = model.rows.find(row=>row.code===code);
    const line = detail.parentElement.insertRow(detail.sectionRowIndex+1);
    line.className = "industry-detail-row";
    const cell = line.insertCell();
    cell.colSpan = detail.cells.length;
    const parts = [["Pool",r.pool && r.pool+(r.out && r.pool!=="Out"?" · Out":""),r.poolStatus?"pool":null],["Daily",r.daily,"pullback","daily"],
      ["Daily",r.dailyPending && r.daily==="Confirm" ? "Pending" : null,"pullback","daily"],
      ["Weekly",r.weekly,"pullback","weekly"],["Exit",r.exit,"exit"],["Structure",r.structure,"structure"]];
    for (const [label,value,target,frame] of parts) {
      if (!value) continue;
      const item=document.createElement(target?"button":"span");
      item.textContent=label+" · "+value+(target?" ›":"");
      if (target) item.addEventListener("click",()=>window.BFNavigation.inspect(target,
        {code,industry:rs.cohort.industryForCode(code),reference:r.reference,mid:model.mid,frame,poolStatus:r.poolStatus,pending:value==="Pending"}));
      cell.append(item);
    }
    if (!cell.children.length) cell.textContent=r.tag==="Base"?"Weekend member · No current setup":"Tracked · No current setup";
    if (model.mid && r.tag==="New") cell.append(document.createTextNode(" · New, excluded from industry WTD"));
    if (model.mid && r.wtd==null) cell.append(document.createTextNode(" · WTD unavailable"));
    if (r.confirmDate) cell.append(document.createTextNode(" Daily confirmed "+r.confirmDate+" "));
    if (r.note) cell.append(document.createTextNode(r.note));
    if (r.dailyPending && r.daily==="Confirm") cell.append(document.createTextNode("Also pending"));
  }

  function summarize(group) {
    const base=group.rows.filter(r=>r.base);
    const changes=base.map(r=>r.wtd).filter(Number.isFinite).sort((a,b)=>a-b);
    const n=changes.length, up=changes.filter(v=>v>0).length;
    const wtd=n?(changes[Math.floor((n-1)/2)]+changes[Math.floor(n/2)])/2:null;
    return {...group,wtd,n,up,base:base.length};
  }
  const pct=v=>v==null?"—":(v>0?"+":"")+v.toFixed(2)+"%";
  const change=v=>'<span class="'+(v>0?"gain":v<0?"loss":"")+'">'+pct(v)+'</span>';
  const stamp=d=>d?new Date(d+"T00:00:00Z").toLocaleDateString("en-US",{
    month:"short",day:"numeric",year:"numeric",timeZone:"UTC"}):"—";

  function render() {
    if (!model) return;
    const {rows,available,date,mid,base,issues}=model;
    const groups=views.groupRows(rows,summarize,rs.cohort);
    panel.dataset.mid=String(mid);
    caption.textContent=(mid?"Midweek · "+(base && base<date?stamp(base)+" → ":""):"Complete · ")+stamp(date);
    const missing=Object.entries({daily:"Daily",weekly:"Weekly",exit:"Exit",structure:"Structure"})
      .filter(([k])=>!available[k]).map(([,label])=>label).concat(issues);
    const notes=[];
    if (missing.length) notes.push("Unavailable · "+missing.join(", "));
    const exits=rows.filter(r=>r.exit);
    const noData=exits.filter(r=>r.exit==="No Data").length;
    if (noData) notes.push("Exit · No Data "+noData+"/"+exits.length);
    if (rs.sourceDate() && rs.sourceDate()!==date) notes.push("RS · "+stamp(rs.sourceDate()));
    const count=groups.reduce((n,g)=>n+g.n,0), total=groups.reduce((n,g)=>n+g.base,0);
    if (mid && count<total) notes.push("WTD coverage "+count+"/"+total);
    status.textContent=notes.join("   ·   ");
    if (retryNeeded) {
      const retry=document.createElement("button");
      retry.textContent="Retry";
      retry.addEventListener("click",retryMissing);
      status.append(" ",retry);
    }
    const metric=(name,test,source)=>[name,g=>available[source]===false?null:g.rows.filter(test).length,null,true];
    const metrics=[
      ["Stocks",g=>g.rows.length],
      metric("Near",r=>r.near || r.setup),
      metric("Unconfirmed",r=>r.unconfirmed),metric("Actionable",r=>r.action),
      metric("Daily",r=>r.daily==="Confirm","daily"),
      metric("Weekly",r=>r.weekly==="Confirm","weekly"),
      metric("Recovery",r=>r.reclaimed || r.recovered,"exit")
    ];
    if (mid) metrics.push(["WTD",g=>g.wtd,change],["Up",g=>g.n?g.up/g.n:null,
      (_,g)=>g.n?g.up+"/"+g.n+(g.n<g.base?"*":""):"—"]);
    const columns=["Code","RS","Breakout","Vs Ref","Daily","Weekly","Exit","Structure"];
    if (mid) columns.push("WTD");
    const values=r=>[r.code,views.stockRS(r.code),r.pool,r.distance,r.daily,r.weekly,r.exit,r.structure,
      ...(mid?[r.wtd]:[])];
    const events=new Set(["Near","Unconfirmed","Actionable","Confirm","Reclaimed","Confirmed","Both"]);
    const html=views.industryHtml({groups,columns,values,metrics,scope:"overview",headings:["Industry","RS"],help,
      emptyText:missing.length?"Snapshot incomplete":"No stocks tracked",
      summary:g=>g.name+(mid?" · WTD "+g.n+"/"+g.base:""),
      expanded:state.expandedIndustries,...views.referencePresentation(rows.length>0),
      rowHtml:r=>{
        const cells=values(r).map((v,i)=>{
          const value=i===8?change(v):i===3?pct(v):escape(v);
          const tag=i===0 && r.tag?"<small>"+r.tag+"</small>":"";
          return '<td'+(events.has(v)?" data-event":"")+'>'+value+tag+'</td>';
        });
        return '<tr data-code="'+escape(r.code)+'">'+cells.join("")+'</tr>';
      }
    });
    views.replaceIndustry(panel,html,state,select,()=>selected);
    showSelection();
    guide.innerHTML=Object.entries(help).filter(([key])=>mid || !["WTD","Up"].includes(key))
      .map(([key,value])=>"<div><b>"+escape(key)+"</b> "+escape(value)+"</div>").join("")+
      "<div>0 表示有效零值，— 表示无对应记录或数据缺失。"+(mid?"* 表示部分成员缺少可比行情。":"")+"</div>";
  }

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
    if (retryNeeded) refresh().catch(()=>{caption.textContent="Load failed. Reopen to retry.";});
  }
  panel.addEventListener("bf-view-shown",retryMissing);
  data.initializeOnShow([panel],refresh,()=>{ caption.textContent="Snapshot unavailable. Reopen to retry."; });
})();
