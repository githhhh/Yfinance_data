(() => {
"use strict";
var data=null, selectedCode=null, eventFilter=null, currentRows=[];
function $(id){return document.getElementById(id)}
const exitView=$("exit-view"),structureView=$("structure-view");
const table=window.BFSecondaryTable,views=window.BFReviewViews;
const exitViewState=views.createState(),structureViewState=views.createState();
const exitIndustrySelected={complete:null,midweek:null};
let structureIndustrySelected=null,structureRows=[];
const exitIndustryCode=()=>exitIndustrySelected[$("period").value];
const exitSorts={complete:null,midweek:null};
let structureSort=null;
const exitSort=()=>exitSorts[$("period").value];
const syncExitSort=table.attach(exitView.querySelector("thead"),exitSort,
 state=>{exitSorts[$("period").value]=state},rerender,$("exit-reset"));
const syncStructureSort=table.attach(structureView.querySelector("thead"),()=>structureSort,
 state=>{structureSort=state},renderStructure,$("structure-reset"));
function esc(v){return String(v==null?"":v).replace(/[&<>"']/g,function(c){return {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]})}
function num(v){if(v==null||v==="")return null;var n=Number(v);return Number.isFinite(n)?n:null}
function money(v){var n=num(v);return n===null?"—":"$"+n.toFixed(2)}
function pct(v){var n=num(v);return n===null?"—":(n>0?"+":"")+n.toFixed(2)+"%"}
function week(v){if(!/^\d{4}-\d{2}-\d{2}$/.test(String(v||"")))return null;var d=new Date(v+"T00:00:00Z");if(!Number.isFinite(d.getTime()))return null;d.setUTCDate(d.getUTCDate()-(d.getUTCDay()+6)%7);return d.toISOString().slice(0,10)}
function age(start,end){var s=week(start),e=week(end);if(!s||!e)return null;var n=Math.round((Date.parse(e)-Date.parse(s))/604800000);return n>=0?n:null}
function events(row){return Array.isArray(row.events)?row.events:[]}
function pendingData(row){return row.phase==="AWAITING_DATA"&&!events(row).some(function(e){return e.type==="POOL_EXIT"})}
function lastExitWeek(row){var exits=events(row).filter(function(e){return e.type==="POOL_EXIT"});return exits.length?exits[exits.length-1].week:row.absence_week}
function inWeek(row,type,snapshotWeek){return events(row).some(function(e){return e.type===type&&e.week===snapshotWeek})}
function priorLost(row,limit){var matching=events(row).filter(function(e){return e.type==="CEILING_LOST"&&e.week<=limit});return matching.length?matching[matching.length-1]:null}

/* Only Watch Engine establishes the lost-pullback path. */
function qualification(row){
 return events(row).find(function(e){return e.type==="PULLBACK_LOST"})||null;
}
function confirmedOnPath(row){
 var q=qualification(row);if(!q)return null;
 var candidates=events(row).filter(function(e){
  return e.type==="PENDING_CONFIRMED"||e.type==="PENDING_BLOCKED";
 }).map(function(e){
  var date=e.type==="PENDING_CONFIRMED"?e.confirm_date:e.historical_confirmation;
  var w=week(date);return w&&w>=q.week?{date:date,week:w,discovered:e.week,type:e.type}:null;
 }).filter(Boolean);
 candidates.sort(function(a,b){return a.week.localeCompare(b.week)});
 return candidates.length?candidates[0]:null;
}
function focusEvent(row,type,w){
 if(row.phase==="TREND_ENDED")return false;
 var q=qualification(row);if(!q)return false;
 return events(row).some(function(e){
  return e.type===type&&e.week===w&&e.week>=q.week;
 });
}

function selectedView(row){var e=events(row),interval=pathAge(row,week(row.snapshot_date));var msg="";
 var q=qualification(row),completed=confirmedOnPath(row);
 if(row.phase==="TREND_ENDED"){
  var ended=e.filter(function(x){return x.type==="TREND_ENDED"}).slice(-1)[0];
  msg="Old trend ended."+(ended?" Confirmed week "+ended.confirm_week+"; observed week "+ended.week+".":"");
 }else if(pendingData(row)){
  msg="Market data unavailable. No verified Pool Exit; the last confirmed membership remains under observation.";
 }else if(q&&completed){
  msg="First native pullback confirmation: "+completed.date+".";
  if(completed.type==="PENDING_BLOCKED")msg+=" Discovered in week "+completed.discovered+"; not a new signal this week.";
  if(row.pending_status==="HISTORY_UNAVAILABLE"||row.pending_status==="SCALE_UNVERIFIED")msg+=" Current scanner evidence unavailable; historical completion remains valid.";
 }else if(q&&row.pending_status==="PENDING"){
  msg="Verified lost-pullback path · awaiting the native first confirmation.";
 }else if(q){
  msg="Verified lost-pullback path · confirmation not yet established. Missing history does not cancel its qualification.";
 }else if(row.pending_status==="PENDING_BLOCKED"){
  var blocked=e.filter(function(x){return x.type==="PENDING_BLOCKED"}).slice(-1)[0];
  msg="Historical first confirmation"+(blocked&&blocked.historical_confirmation?" ("+blocked.historical_confirmation+")":"")+" without a verified lost-pullback qualification.";
 }else{
  msg="Pullback Lost qualification not established. Generic BF Exit Watch remains available.";
 }
 var ordered=e.slice().sort(function(a,b){return String(a.week).localeCompare(String(b.week))||String(a.type).localeCompare(String(b.type))});
 var labels={POOL_EXIT:"Pool Exit",CEILING_LOST:"Ceiling Lost",PULLBACK_LOST:"Pullback Lost",ZONE_TOUCH:"Zone Touch",PENDING_CONFIRMED:"Pending Confirmed",CEILING_RECLAIMED:"Ceiling Reclaimed",POOL_RETURN:"Pool Return",PENDING_BLOCKED:"Prior Confirm",COVERAGE_GAP:"Coverage Gap",TREND_ENDED:"Trend Ended"};
 var timeline=(row.breakout_date?'<span class="watch-node">Breakout · '+esc(row.breakout_date)+'</span>':"")+ordered.map(function(x){return '<span class="watch-node '+(x.type==="PENDING_CONFIRMED"||x.type==="CEILING_RECLAIMED"?"important":"")+'" title="'+esc(x.censored_by_gap?"Observed by this week; exact crossing date unavailable":x.week||"")+'">'+esc(labels[x.type]||x.type)+" · "+esc(x.week||"")+(x.type==="POOL_EXIT"&&x.reason?" · "+esc(x.reason):"")+(x.type==="PENDING_BLOCKED"&&x.historical_confirmation?" · confirmed "+esc(x.historical_confirmation):"")+(x.censored_by_gap?" *":"")+"</span>"}).join("");
 var duration=interval.short!=="—"?" · "+interval.long:"";
 var pool=String(row.current_in_pool).toLowerCase()==="true"||row.phase==="RETURNED";
 return '<div class="watch-selected-head"><strong class="watch-selected-code">'+esc(row.code)+'</strong><span class="watch-selected-label">'+esc(pathLabel(row,week(row.snapshot_date)))+' · '+esc(row.phase||"")+'</span></div>'+
 '<div class="watch-selected-facts"><div class="watch-fact"><small>Original Ceiling</small><strong>'+esc(money(row.original_ceiling))+'</strong></div><div class="watch-fact"><small>Latest Close</small><strong>'+esc(money(row.latest_close))+'</strong></div><div class="watch-fact"><small>Vs Original</small><strong>'+esc(pct(row.vs_original_pct))+'</strong></div><div class="watch-fact"><small>Pending High</small><strong>'+esc(money(row.pending_high))+'</strong></div></div>'+
 '<div class="watch-selected-foot">Original breakout: '+esc(row.breakout_date||"—")+(pendingData(row)?' · Missing since: '+esc(row.absence_week||"—")+' · Pool: UNOBSERVED':' · Exit observed: '+esc(lastExitWeek(row)||"—")+' · Pool: '+(pool?'IN':'OUT'))+duration+(pool?' · <a href="#pool" data-dashboard-link="pool">View BF Pool</a>':"")+'</div>'+
 '<div class="watch-detail"><b>Observed path</b><div class="watch-timeline">'+(timeline||'<span class="watch-node">No dated event</span>')+'</div><div class="watch-note">'+esc(msg)+'</div>'+(e.some(function(x){return x.censored_by_gap})?'<div class="watch-alert">* Missing observations: exact crossing week is not verified.</div>':"")+'</div>';
}
function pathLabel(r,w){
 if(r.phase==="TREND_ENDED")return "Trend Ended";
 if(focusEvent(r,"PENDING_CONFIRMED",w)&&focusEvent(r,"CEILING_RECLAIMED",w))return "Confirmed · Reclaimed";
 if(focusEvent(r,"PENDING_CONFIRMED",w))return "Pending Confirmed";
 if(focusEvent(r,"CEILING_RECLAIMED",w))return "Ceiling Reclaimed";
 if(r.phase==="RETURNED")return "Returned"+(r.pending_status==="PENDING"?" · Pending":"");
 if(r.phase==="AWAITING_DATA")return "No Data";
 if(r.phase==="PROVISIONAL_OUT")return "Provisional Out";
 if(qualification(r))return confirmedOnPath(r)?"Pullback Confirmed":r.pending_status==="PENDING"?"Lost · Pending":"Lost · Watching";
 if(r.price_state==="BELOW_ORIGINAL")return "Ceiling Lost";
 if(r.pending_status==="PENDING")return "Above · Pending";
 if(inWeek(r,"CEILING_RECLAIMED",w))return "Ceiling Reclaimed · PB unverified";
 if(r.pending_status==="PENDING_BLOCKED")return "Prior Confirm";
 if(inWeek(r,"PENDING_CONFIRMED",w))return "Prior Confirm · PB unverified";
 return r.price_state==="ABOVE_ORIGINAL"?"Above Original":"Unverified";
}
function pathAge(r,snap){
 var q=qualification(r),done=confirmedOnPath(r);
 var n=q?age(q.week,done?done.week:snap):null;
 if(n===null)return {short:"—",long:"No verified Pullback Lost qualification"};
 var label=done?(n===0?"Lost and Confirm observed in same week; order unknown":"Lost → Confirm: "+n+" calendar week"+(n===1?"":"s")):"Since qualified Lost: "+n+" calendar week"+(n===1?"":"s");
 return {short:n+"W",long:label};
}
var structureSelected=null;
var structureLabels={AWAITING_BREAKOUT:"Awaiting Breakout",AWAITING_POOL_ENTRY:"Awaiting Pool Entry",CEILING_LOST:"Ceiling Lost",TREND_ENDED:"Trend Ended",STRUCTURE_UNAVAILABLE:"Unavailable"};
function renderStructure(){
 var s=data&&data.structure||{status:"MISSING",rows:[]},m=s.meta||{},rows=s.rows||[];
 var filter=$("structure-state").value;
 var visible=rows.filter(function(r){return filter==="ALL"||(filter==="DEFAULT"?r.default_visible:filter==="NEAR_BREAKOUT"?r.state==="AWAITING_BREAKOUT"&&r.default_visible:r.state===filter)});
 visible=table.order(visible,structureSort,function(r,field){
  return {code:r.code,rs:table.rsValue(r.code),state:structureLabels[r.state],ceiling:num(r.ceiling),vs:num(r.vs_ceiling_pct)}[field];
 });
 syncStructureSort();
 table.refreshReferenceInfo(structureView);
 var available=s.status==="AVAILABLE"||s.status==="EMPTY";
 var count=function(state,focus){return rows.filter(function(r){return r.state===state&&(!focus||r.default_visible)}).length};
 $("structure-near-count").textContent=available?count("AWAITING_BREAKOUT",true):"—";
 $("structure-breakout-total").textContent=available?"Near / "+count("AWAITING_BREAKOUT",false)+" total":"Near Ceiling";
 $("structure-entry-count").textContent=available?count("AWAITING_POOL_ENTRY",false):"—";
 $("structure-lost-count").textContent=available?count("CEILING_LOST",false):"—";
 structureView.querySelectorAll("[data-structure-filter]").forEach(function(b){b.setAttribute("aria-pressed",String(filter===b.dataset.structureFilter))});
 $("structure-asof").textContent=(m.snapshot_date||"No snapshot")+" · "+(m.snapshot_kind||"").toUpperCase()+(m.snapshot_kind==="midweek"?" · Provisional":"")+" · "+s.status;
 $("structure-count").textContent=visible.length+" / "+rows.length;
 var counts=Object.keys(structureLabels).map(function(k){return structureLabels[k]+": "+rows.filter(function(r){return r.state===k}).length;});
 $("structure-summary").textContent=available?counts.join(" · ")+" · Focus ≥ "+m.pre_breakout_alert_min_pct+"% · Scanned "+m.scanned_count+" · Excluded "+m.excluded_count:(m.failure_details||"Current observation unavailable");
 $("structure-rows").innerHTML=visible.length?visible.map(function(r){
  var ev=(r.current_events||[]).join(" · ");
  var limited=r.gap_weeks?'<span title="Missing market weeks: evidence limited" aria-label="Evidence limited"> *</span>':"";
  return '<tr data-structure-code="'+esc(r.code)+'" tabindex="0" aria-selected="'+(structureSelected===r.code?"true":"false")+'"><td class="watch-code">'+esc(r.code)+'</td><td class="watch-rs">'+esc(table.rsDisplay(r.code))+'</td><td>'+esc(structureLabels[r.state])+limited+(ev?'<small class="watch-row-sub">'+esc(ev)+'</small>':"")+'</td><td>'+esc(money(r.ceiling))+'</td><td>'+esc(pct(r.vs_ceiling_pct))+'</td></tr>';
 }).join(""):'<tr><td colspan="5" class="watch-no-rows">'+esc(s.status==="AVAILABLE"?"No matching observations":s.status==="EMPTY"?"No observations":s.status)+'</td></tr>';
 structureRows=visible;
 if(!visible.some(r=>r.code===structureSelected))structureSelected=null;
 if(!visible.some(r=>r.code===structureIndustrySelected))structureIndustrySelected=null;
 updateStructureSelection();
 renderStructureIndustry();
}
function structureDetailHtml(r){
 if(!r)return "Select a ticker to inspect the current structure.";
 var parts=["Ceiling "+money(r.ceiling)+" · formed "+(r.ceiling_date||"—"),"Close "+money(r.latest_close),"Breakout "+(r.breakout_date||"—"),"Lost "+(r.last_loss_date||"—"),"Reclaim "+(r.last_reclaim_date||"—"),"Trade pullback touch "+(r.pullback_touch_date||"—"),"Trade pullback confirmation "+(r.pullback_confirm_date||"—"),(r.pullback_confirm_date?"Trade confirmed high ":"Trade pending high ")+money(r.pending_high),"Trend ended "+(r.trend_end_date||"—")];
 if(r.gap_weeks)parts.push("Evidence limited · "+r.gap_weeks+" missing market weeks");
 if(r.unavailable_reason)parts.push(r.unavailable_reason);
 if(!r.exit_link_available)parts.push("Exit Watch association unavailable");
 else if(r.exit_phase)parts.push("Exit Watch · "+r.exit_phase+" · frozen Ceiling "+money(r.exit_original_ceiling));
 return '<strong>'+esc(r.code)+'</strong><div class="watch-timeline">'+parts.map(function(p){return '<span class="watch-node">'+esc(p)+'</span>'}).join("")+'</div>';
}
function updateStructureSelection(){
 const rows=structureView.querySelectorAll("#structure-rows tr[data-structure-code]");
 rows.forEach(tr=>tr.setAttribute("aria-selected",String(tr.dataset.structureCode===structureSelected)));
 if(structureViewState.view==="STOCK")$("structure-detail").innerHTML=structureDetailHtml(structureRows.find(r=>r.code===structureSelected));
}
function updateStructureIndustrySelection(){
 const row=structureRows.find(r=>r.code===structureIndustrySelected);
 const html=row?structureDetailHtml(row):null;
 views.updateIndustrySelection(structureView,structureIndustrySelected,html);
 if(structureViewState.view==="INDUSTRY")$("structure-detail").innerHTML=structureDetailHtml(row);
}
function renderStructureIndustry(){
 const groups=views.groupRows(structureRows);
 const html=views.industryHtml({groups,expanded:structureViewState.expandedIndustries,
  columns:["股票","相对强度","结构状态","距上沿"],
  values:r=>[r.code,views.stockRS(r.code),structureLabels[r.state],num(r.vs_ceiling_pct)],
  metrics:[["股票数",g=>g.rows.length],["临近突破",g=>g.rows.filter(r=>r.state==="AWAITING_BREAKOUT"&&r.default_visible).length],
    ["等待入池",g=>g.rows.filter(r=>r.state==="AWAITING_POOL_ENTRY").length]],
  rowHtml:r=>'<tr data-code="'+esc(r.code)+'"><td class="industry-code">'+esc(r.code)+'</td><td>'+esc(views.rsText(views.stockRS(r.code)))+'</td><td title="'+esc(structureLabels[r.state])+'">'+esc(structureLabels[r.state])+(r.gap_weeks?' *':'')+'</td><td>'+esc(pct(r.vs_ceiling_pct))+'</td></tr>',
  ...views.referencePresentation(structureRows.length>0),label:"Structure industries"});
 views.replaceIndustry(structureView,html,structureViewState,code=>{
  structureIndustrySelected=structureIndustrySelected===code?null:code;updateStructureIndustrySelection();
 },()=>structureIndustrySelected);
 updateStructureIndustrySelection();
}

$("structure-state").addEventListener("change",renderStructure);
structureView.querySelectorAll("[data-structure-filter]").forEach(function(b){b.addEventListener("click",function(){
 $("structure-state").value=$("structure-state").value===b.dataset.structureFilter?"DEFAULT":b.dataset.structureFilter;renderStructure();
})});
$("structure-list-shell").addEventListener("keydown",function(e){
 if(e.key!=="ArrowDown"&&e.key!=="ArrowUp")return;
 var visible=Array.from(structureView.querySelectorAll("#structure-rows tr[data-structure-code]"));
 if(!visible.length)return;e.preventDefault();
 var i=visible.findIndex(function(r){return r.dataset.structureCode===structureSelected});
 var n=i<0?(e.key==="ArrowDown"?0:visible.length-1):Math.max(0,Math.min(visible.length-1,i+(e.key==="ArrowDown"?1:-1)));
 structureSelected=visible[n].dataset.structureCode;updateStructureSelection();
 var tr=Array.from(structureView.querySelectorAll("#structure-rows tr[data-structure-code]")).find(function(r){return r.dataset.structureCode===structureSelected});
 if(tr)tr.scrollIntoView({block:"nearest"});
});
function selectStructure(e){
 var tr=e.target.closest("tr[data-structure-code]");if(!tr)return;
 structureSelected=tr.dataset.structureCode;updateStructureSelection();
}
$("structure-rows").addEventListener("click",selectStructure);
$("structure-rows").addEventListener("keydown",function(e){if(e.key==="Enter"||e.key===" "){e.preventDefault();selectStructure(e)}});
function rerender(){
 if(!data)return;
 var period=$("period"),midweekAvailable=data.available&&!data.midweek_fallback&&Boolean(data.dates.midweek);
 period.querySelector('option[value="midweek"]').disabled=!midweekAvailable;
 if(!midweekAvailable)period.value="complete";
 var source=period.value,snap=data.dates[source],w=week(snap);
 var display=(data[source]||[]).filter(function(r){return ["OBSERVING","AWAITING_DATA","PROVISIONAL_OUT","RETURNED","TREND_ENDED"].includes(r.phase)});
 var confirmed=display.filter(function(r){return focusEvent(r,"PENDING_CONFIRMED",w)}).length;
 var reclaimed=display.filter(function(r){return focusEvent(r,"CEILING_RECLAIMED",w)}).length;
 $("asof").textContent=(snap||"No dated rows")+" · "+source.toUpperCase()+(data.available?(midweekAvailable?"":" · Midweek unavailable/stale"):" · unavailable");
 $("count").innerHTML="<strong>"+display.length+"</strong> cycles";
 $("confirmed-count").textContent=confirmed;
 $("reclaimed-count").textContent=reclaimed;
 ["PENDING_CONFIRMED","CEILING_RECLAIMED"].forEach(function(type){exitView.querySelector('[data-event-filter="'+type+'"]').setAttribute("aria-pressed",eventFilter===type?"true":"false")});
 $("clear").hidden=!eventFilter;
 var reason=$("reason").value;
 currentRows=display.filter(function(r){return (reason==="ALL"||r.last_exit_reason===reason)&&(!eventFilter||focusEvent(r,eventFilter,w))});
 currentRows.sort(function(a,b){
  var rank=function(r){return r.phase==="TREND_ENDED"?5:focusEvent(r,"PENDING_CONFIRMED",w)?0:focusEvent(r,"CEILING_RECLAIMED",w)?1:qualification(r)?2:r.phase==="RETURNED"?3:4};
  return rank(a)-rank(b)||String(a.code).localeCompare(String(b.code))
 });
 currentRows=table.order(currentRows,exitSort(),function(r,field){
  const interval=pathAge(r,w);
  return {code:r.code,rs:table.rsValue(r.code),observation:pathLabel(r,w),vs:num(r.vs_original_pct),
   weeks:interval.short==="—"?null:parseInt(interval.short,10),reason:pendingData(r)?"NO DATA":r.last_exit_reason||"UNVERIFIED"}[field];
 });
 syncExitSort();
 table.refreshReferenceInfo(exitView);
 $("list-title").textContent=(eventFilter==="PENDING_CONFIRMED"?"Pending Confirmed":eventFilter==="CEILING_RECLAIMED"?"Ceiling Reclaimed":"Observation")+" · "+currentRows.length;
 $("rows").innerHTML=currentRows.length?currentRows.map(function(r){
  var t=pathLabel(r,w),v=num(r.vs_original_pct),interval=pathAge(r,w),emph=focusEvent(r,"PENDING_CONFIRMED",w)||focusEvent(r,"CEILING_RECLAIMED",w);
  var status=r.phase==="TREND_ENDED"?"Old trend ended":pendingData(r)?"No verified Pool Exit":qualification(r)?(confirmedOnPath(r)?"Native first confirmation completed":r.pending_status==="PENDING"?"Native confirmation pending":"Confirmation not established"):r.pending_status==="PENDING"?"Pending · path unverified":r.phase==="RETURNED"?"Back in BF Pool":"";
  return '<tr data-code="'+esc(r.code)+'" tabindex="-1" aria-selected="'+(selectedCode===r.code?"true":"false")+'" class="'+(selectedCode===r.code?"is-selected":"")+'">'+
  '<td class="watch-code" title="'+esc(r.code)+'">'+esc(r.code)+'</td>'+
  '<td class="watch-rs">'+esc(table.rsDisplay(r.code))+'</td>'+
  '<td title="'+esc(t)+'"><span class="'+(emph?"watch-event-strong":"")+'">'+esc(t)+'</span>'+(status?'<small class="watch-row-sub">'+esc(status)+'</small>':"")+'</td>'+
  '<td class="'+(v!==null?(v<0?"watch-vs-negative":"watch-vs-positive"):"")+'">'+esc(pct(v))+'</td>'+
  '<td title="'+esc(interval.long)+'">'+esc(interval.short)+'</td><td>'+esc(pendingData(r)?"NO DATA":r.last_exit_reason||"UNVERIFIED")+'</td></tr>';
 }).join(""):'<tr><td colspan="6" class="watch-no-rows">'+(eventFilter?"No qualified pullback "+esc(eventFilter==="PENDING_CONFIRMED"?"confirmation":"Ceiling reclaim")+" in this snapshot.":"No matching observations.")+'</td></tr>';
 if(!currentRows.some(function(r){return r.code===selectedCode}))selectedCode=null;
 if(!currentRows.some(r=>r.code===exitIndustryCode()))exitIndustrySelected[source]=null;
 selectCode(selectedCode);
 renderExitIndustry();
}
function selectCode(code){
 selectedCode=code;
 var chosen=currentRows.find(function(r){return r.code===code})||null;
 exitView.querySelectorAll("#rows tr[data-code]").forEach(function(tr){var hit=tr.dataset.code===code;tr.classList.toggle("is-selected",hit);tr.setAttribute("aria-selected",hit?"true":"false");tr.setAttribute("aria-expanded",hit?"true":"false")});
 var old=exitView.querySelector(".watch-detail-row");if(old)old.remove();
 if(exitViewState.view==="STOCK")setExitOverview(chosen);
 if(chosen){
  var target=Array.from(exitView.querySelectorAll("#rows tr[data-code]")).find(function(x){return x.dataset.code===code});
  if(target){var tr=document.createElement("tr");tr.className="watch-detail-row";var td=document.createElement("td");td.colSpan=6;td.innerHTML=selectedView(chosen);tr.appendChild(td);target.insertAdjacentElement("afterend",tr);}
 }
}
function setExitOverview(chosen){
 $("selected").innerHTML=chosen?selectedView(chosen):'<div class="watch-empty-selected">Select a ticker to inspect the original Ceiling and observed event path.</div>';
}
function updateExitIndustrySelection(){
 const chosen=currentRows.find(r=>r.code===exitIndustryCode());
 views.updateIndustrySelection(exitView,exitIndustryCode(),chosen?selectedView(chosen):null);
 if(exitViewState.view==="INDUSTRY")setExitOverview(chosen);
}
function renderExitIndustry(){
 const groups=views.groupRows(currentRows);
 const w=week(data.dates[$("period").value]);
 const html=views.industryHtml({groups,expanded:exitViewState.expandedIndustries,
  columns:["股票","相对强度","观察状态","距旧上沿"],
  values:r=>[r.code,views.stockRS(r.code),pathLabel(r,w),num(r.vs_original_pct)],
  metrics:[["观察周期",g=>g.rows.length],["回撤确认",g=>g.rows.filter(r=>focusEvent(r,"PENDING_CONFIRMED",w)).length],
    ["收复上沿",g=>g.rows.filter(r=>focusEvent(r,"CEILING_RECLAIMED",w)).length]],
  rowHtml:r=>'<tr data-code="'+esc(r.code)+'"><td class="industry-code">'+esc(r.code)+'</td><td>'+esc(views.rsText(views.stockRS(r.code)))+'</td><td title="'+esc(pathLabel(r,w))+'">'+esc(pathLabel(r,w))+'</td><td>'+esc(pct(r.vs_original_pct))+'</td></tr>',
  ...views.referencePresentation(currentRows.length>0),label:"Exit Watch industries"});
 views.replaceIndustry(exitView,html,exitViewState,code=>{
  exitIndustrySelected[$("period").value]=exitIndustryCode()===code?null:code;updateExitIndustrySelection();
 },exitIndustryCode);
 updateExitIndustrySelection();
}
views.mountToggle(exitView,exitViewState,()=>{
 if(exitViewState.view==="STOCK")selectCode(selectedCode);
 else updateExitIndustrySelection();
});
views.mountToggle(structureView,structureViewState,()=>{
 if(structureViewState.view==="STOCK")updateStructureSelection();
 else updateStructureIndustrySelection();
});
window.matchMedia?.("(max-width: 760px)")?.addEventListener("change",()=>{
 if(exitViewState.view==="INDUSTRY")updateExitIndustrySelection();
 if(structureViewState.view==="INDUSTRY")updateStructureIndustrySelection();
});
$("rows").addEventListener("click",function(e){var tr=e.target.closest("tr[data-code]");if(tr)selectCode(tr.dataset.code===selectedCode?null:tr.dataset.code)});
$("list-shell").addEventListener("keydown",function(e){
 if(e.key!=="ArrowDown"&&e.key!=="ArrowUp")return;
 if(!currentRows.length)return;e.preventDefault();
 var ix=currentRows.findIndex(function(r){return r.code===selectedCode});
 var next=Math.max(0,Math.min(currentRows.length-1,ix+(e.key==="ArrowDown"?1:-1)));
 if(ix<0)next=e.key==="ArrowDown"?0:currentRows.length-1;
 selectCode(currentRows[next].code);
 var tr=Array.from(exitView.querySelectorAll("#rows tr[data-code]")).find(function(t){return t.dataset.code===selectedCode});
 if(tr)tr.scrollIntoView({block:"nearest"});
});
$("period").addEventListener("change",function(){eventFilter=null;rerender()});
$("reason").addEventListener("change",rerender);
$("clear").addEventListener("click",function(){eventFilter=null;rerender()});
exitView.querySelectorAll("[data-event-filter]").forEach(function(b){b.addEventListener("click",function(){eventFilter=eventFilter===b.dataset.eventFilter?null:b.dataset.eventFilter;rerender()})});
// Refreshing RS is display-only; reapply a manually selected RS order, otherwise
// update cells in place without perturbing the authority order or selection.
$("app").addEventListener("bf-rs-updated",function(){
 if(!data)return;
 if(exitSort()?.field==="rs")rerender();
 else {
  table.refreshReferenceInfo(exitView);
  exitView.querySelectorAll("#rows tr[data-code]").forEach(tr=>{tr.querySelector(".watch-rs").textContent=table.rsDisplay(tr.dataset.code)});
  renderExitIndustry();
 }
 if(structureSort?.field==="rs")renderStructure();
 else {
  table.refreshReferenceInfo(structureView);
  structureView.querySelectorAll("#structure-rows tr[data-structure-code]").forEach(tr=>{tr.querySelector(".watch-rs").textContent=table.rsDisplay(tr.dataset.structureCode)});
  renderStructureIndustry();
 }
});
// Industry sort memory is keyed by the expansion set. Keep both private
// for the duration of a visit, including when switching to Industry.
function temporaryView(state) {
 const saved={...state};
 state.expandedIndustries=new Set(state.expandedIndustries);
 state.viewScroll={STOCK:0,INDUSTRY:0};
 return ()=>Object.assign(state,saved);
}
exitView.addEventListener("bf-inspect",({detail})=>{
 const restore=temporaryView(exitViewState);
 const prior={sorts:{...exitSorts},period:$("period").value,reason:$("reason").value,eventFilter,selectedCode,
  view:exitViewState.view,industry:{...exitIndustrySelected}};
 detail.restoreOnLeave(()=>{
  restore();
  Object.assign(exitSorts,prior.sorts);
  $("period").value=prior.period;
  $("reason").value=prior.reason;
  eventFilter=prior.eventFilter;
  selectedCode=prior.selectedCode;
  Object.assign(exitIndustrySelected,prior.industry);
  exitViewState.view=prior.view;
  views.applyView(exitView,exitViewState);
  rerender();
 });
 $("period").value=detail.mid?"midweek":"complete";
 $("reason").value="ALL";
 eventFilter=null;
 exitViewState.view="STOCK";
 views.applyView(exitView,exitViewState);
 selectedCode=detail.code;
 rerender();
});
structureView.addEventListener("bf-inspect",({detail})=>{
 const restore=temporaryView(structureViewState);
 const prior={structureSort,filter:$("structure-state").value,view:structureViewState.view,
  structureSelected,structureIndustrySelected};
 detail.restoreOnLeave(()=>{
  restore();
  structureSort=prior.structureSort;
  $("structure-state").value=prior.filter;
  structureViewState.view=prior.view;
  structureSelected=prior.structureSelected;
  structureIndustrySelected=prior.structureIndustrySelected;
  views.applyView(structureView,structureViewState);
  renderStructure();
 });
 $("structure-state").value="DEFAULT";
 structureViewState.view="STOCK";
 views.applyView(structureView,structureViewState);
 structureSelected=detail.code;
 renderStructure();
});
window.BFWatchFacts={week,focusEvent,pathLabel,structureLabels};
// Both Watch views consume the same payload. Their controls and selection
// remain mounted; navigation never invokes either renderer.
window.BFDashboardData.initializeOnShow([exitView,structureView], async function(){
 await window.BFDashboardData.loadWatch(function(payload){
  data=payload;
  rerender();renderStructure();
 });
},function(){
 data={available:false,complete:[],midweek:[],dates:{}};
 rerender();renderStructure();
});
})();
