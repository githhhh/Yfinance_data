"use strict";
const {assertDesktopListHeight} = require("./desktop_list_height.cjs");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const net = require("node:net");
const path = require("node:path");
const {spawn} = require("node:child_process");
const {chromium} = require("playwright");

const port = 8766;
const site = path.resolve("_site");
const server = spawn("python", ["-m", "http.server", String(port), "--directory", site], {stdio:"ignore"});
const malicious = "<img src=x onerror=window.__xss=1>";
const snap = "2026-11-06";
const event = (type, week, extra={}) => ({id:type+":"+week, type, week, ...extra});
const row = (code, overrides={}) => ({
  code, snapshot_date:snap, original_ceiling:100, current_ceiling:110,
  breakout_date:"2026-09-07", absence_week:"2026-10-26",
  current_in_pool:false, last_exit_reason:"CEILING", phase:"OBSERVING",
  price_state:"BELOW_ORIGINAL", vs_original_pct:-3, latest_close:97,
  pending_high:"", pending_status:"NONE",
  events:[event("POOL_EXIT", "2026-10-26", {reason:"CEILING"})],
  ...overrides
});
const rows = [
  row("CONFIRM", {
    pending_status:"CONFIRMED", pending_high:112, latest_close:114,
    price_state:"ABOVE_ORIGINAL", vs_original_pct:14,
    events:[event("CEILING_LOST", "2026-10-26"),event("PULLBACK_LOST","2026-10-26"),
      event("ZONE_TOUCH","2026-10-26"),event("PENDING_CONFIRMED","2026-11-02",{pending_high:112,confirm_date:"2026-11-06"})]
  }),
  row("RECLAIM", {
    pending_status:"PENDING", pending_high:118, latest_close:102,
    price_state:"ABOVE_ORIGINAL", vs_original_pct:2,
    events:[event("CEILING_LOST","2026-10-26"),event("PULLBACK_LOST","2026-10-26"),
      event("CEILING_RECLAIMED","2026-11-02")]
  }),
  row("DUAL", {
    pending_status:"CONFIRMED", pending_high:120, latest_close:122,
    price_state:"ABOVE_ORIGINAL", vs_original_pct:22,
    events:[event("CEILING_LOST","2026-10-26"),event("PULLBACK_LOST","2026-10-26"),
      event("PENDING_CONFIRMED","2026-11-02",{confirm_date:"2026-11-06"}),
      event("CEILING_RECLAIMED","2026-11-02")]
  }),
  row("BLOCKED", {
    pending_status:"PENDING_BLOCKED", pending_high:130,
    events:[event("CEILING_LOST","2026-11-02"),
      event("PENDING_BLOCKED","2026-11-02",{historical_confirmation:"2026-09-28"})]
  }),
  row("RETURNED", {
    phase:"RETURNED", current_in_pool:true, pending_status:"PENDING",
    price_state:"ABOVE_ORIGINAL", vs_original_pct:1, latest_close:101,
    pending_high:124,
    events:[event("POOL_EXIT","2026-10-26"),event("POOL_RETURN","2026-11-02")]
  }),
  // Generic Pool exits and historical confirmations must not masquerade as
  // the native scanner's FIRST post-Lost confirmation opportunity.
  row("NOFIRST", {
    pending_status:"PENDING",
    events:[event("CEILING_LOST","2026-11-02")]
  }),
  row("FAKECONFIRM", {
    pending_status:"CONFIRMED", pending_high:125,
    events:[event("PENDING_CONFIRMED","2026-11-02")]
  }),
  row("PRIORRECLAIM", {
    pending_status:"PENDING_BLOCKED",
    price_state:"ABOVE_ORIGINAL", vs_original_pct:4, latest_close:104,
    events:[event("CEILING_LOST","2026-10-26"),
      event("PENDING_BLOCKED","2026-11-02",{historical_confirmation:"2026-09-28"}),
      event("CEILING_RECLAIMED","2026-11-02")]
  }),
  row("LATERRECLAIM", {
    pending_status:"PENDING_BLOCKED", pending_high:106,
    price_state:"ABOVE_ORIGINAL", vs_original_pct:7, latest_close:107,
    events:[event("CEILING_LOST","2026-10-19"),event("PULLBACK_LOST","2026-10-19"),
      event("PENDING_CONFIRMED","2026-10-26",{confirm_date:"2026-10-30"}),
      event("CEILING_RECLAIMED","2026-11-02")]
  }),
  row("CENSORED", {
    pending_status:"PENDING",
    price_state:"ABOVE_ORIGINAL", vs_original_pct:3, latest_close:103,
    events:[event("CEILING_LOST","2026-10-26",{censored_by_gap:true}),
      event("CEILING_RECLAIMED","2026-11-02")]
  }),
  // Same market week can be both qualified and confirmed; no intrabar order
  // is inferred, and the confirmation is not left marked as still pending.
  row("SAMEWEEK", {
    pending_status:"CONFIRMED", pending_high:95, latest_close:98,
    events:[event("CEILING_LOST","2026-11-02"),event("PULLBACK_LOST","2026-11-02"),
      event("PENDING_CONFIRMED","2026-11-02",{confirm_date:"2026-11-06"})]
  }),
  // A W2 confirmation discovered in W3 is a completed path but NOT a W3
  // live Pending Confirmed alert.
  row("LATECONFIRM", {
    pending_status:"PENDING_BLOCKED", latest_close:99,
    events:[event("CEILING_LOST","2026-10-19"),event("PULLBACK_LOST","2026-10-19"),
      event("PENDING_BLOCKED","2026-11-02",{historical_confirmation:"2026-10-30"})]
  }),
  row("TESTX", {
    last_exit_reason:"NO_CEILING", pending_status:"NONE",
    events:[event("POOL_EXIT","2026-10-26",{reason:malicious})]
  }),
  row("GAP", {
    last_exit_reason:"UNVERIFIED", pending_status:"UNVERIFIED",
    events:[event("CEILING_LOST","2026-11-02",{censored_by_gap:true})]
  }),
  row("NOOBS", {
    phase:"AWAITING_DATA", current_in_pool:false, last_exit_reason:"UNVERIFIED",
    latest_close:null, price_state:null, vs_original_pct:null, events:[]
  }),
  row("ENDED", {
    phase:"TREND_ENDED", last_exit_reason:"MA_DEATH_CROSS",
    pending_status:"PENDING", pending_high:125,
    events:[event("POOL_EXIT","2026-10-26"),event("PULLBACK_LOST","2026-10-26"),
      event("TREND_ENDED","2026-11-02",{confirm_week:"2026-11-02"})]
  }),
  row("DEFEREXIT", {
    phase:"OBSERVING", absence_week:"2026-10-19",
    events:[event("POOL_EXIT","2026-11-02",{reason:"CEILING",censored_by_gap:true})]
  })
];
const waitForServer = async () => {
  for(let i=0;i<80;i++){
    try {
      const socket=net.createConnection(port,"127.0.0.1");
      await new Promise((resolve,reject)=>{socket.once("connect",resolve);socket.once("error",reject)});
      socket.destroy();return;
    }catch{await new Promise(resolve=>setTimeout(resolve,100))}
  }
  throw Error("Watch local site did not start");
};
(async () => {
  await waitForServer();
  const executablePath=process.env.CHROMIUM_EXECUTABLE || ["/usr/bin/google-chrome","/usr/bin/chromium","/usr/bin/chromium-browser"].find(fs.existsSync);
  const browser=await chromium.launch(executablePath?{executablePath,headless:true,args:["--no-sandbox"]}:{channel:"chrome",headless:true});
  try {
    for(const width of [1680,1360,1024,760,430,390,350,320]){
      const page=await browser.newPage({viewport:{width,height:844}});
      const errors=[];page.on("pageerror",error=>errors.push(String(error)));
      let watchRequests=0, poolRequests=0, rsRequests=0;
      let releaseRS;
      const rsGate=new Promise(resolve=>{releaseRS=resolve});
      await page.route("**/repos/githhhh/rs-log/commits?**",async route=>{
        rsRequests++;
        await rsGate;
        return route.fulfill({json:[{sha:"watch-rs",commit:{committer:{date:"2026-11-10T00:00:00Z"}}}]});
      });
      await page.route("**/rs-log/watch-rs/output/rs_meta.json", route=>route.fulfill({json:{schema_version:1,market_session:"2026-11-09",generated_at:"2026-11-09T23:00:00Z",stock_count:6,industry_count:1}}));
      await page.route("**/rs-log/watch-rs/output/rs_stocks.csv",route=>route.fulfill({
        body:"Ticker,Percentile,1M_RS_Percentile,3M_RS_Percentile,6M_RS_Percentile,Industry\nCONFIRM,90,90,90,90,Software\nDUAL,25,25,25,25,Software\nENDED,99,99,99,99,Software\nNEAR,7,7,7,7,Software\nWAIT,85,85,85,85,Software\nNOOBS,,90,90,90,Software"
      }));
      await page.route("**/rs-log/watch-rs/output/rs_industries.csv",route=>route.fulfill({
        body:'Industry,Percentile,Tickers\nSoftware,80,"CONFIRM,DUAL,ENDED,NEAR,WAIT"'
      }));
      page.on("request",r=>{ if(r.url().endsWith("/data/dashboard.json"))poolRequests++; });
      await page.route("**/data/pool_exit_watch.json",route=>{watchRequests++;return route.fulfill({
        status:200,contentType:"application/json",
        body:JSON.stringify({available:true,complete:rows,midweek:[row("OLD")],
          dates:{complete:snap,midweek:"2026-10-28"},midweek_fallback:true,
          structure:{status:"AVAILABLE",meta:{snapshot_date:"2026-11-09",snapshot_kind:"midweek",pre_breakout_alert_min_pct:-5,scanned_count:6,excluded_count:0},
            rows:[
              {code:"NEAR",state:"AWAITING_BREAKOUT",ceiling:100,latest_close:100,vs_ceiling_pct:0,default_visible:true,current_events:[],ceiling_date:"2026-10-26",gap_weeks:0,exit_link_available:true},
              {code:"FAR",state:"AWAITING_BREAKOUT",ceiling:100,latest_close:80,vs_ceiling_pct:-20,default_visible:false,current_events:[]},
              {code:"WAIT",state:"AWAITING_POOL_ENTRY",ceiling:100,latest_close:105,vs_ceiling_pct:5,default_visible:true,current_events:[],gap_weeks:1,exit_link_available:true,exit_phase:"PROVISIONAL_OUT",exit_original_ceiling:90},
              {code:"END",state:"TREND_ENDED",default_visible:false,current_events:[]}
            ]}})
      });});
      await page.goto("http://127.0.0.1:8766/pool-exit-watch.html",{waitUntil:"domcontentloaded"});
      await page.waitForURL("**/index.html#exit");
      await page.locator('#rows tr[data-code="CONFIRM"]').waitFor();
      assert.equal(poolRequests,0,"Direct Watch entry must not initialize Pool");
      assert.equal(await page.locator("#rows tr[data-code]").count(),17);
      const order=()=>page.locator("#rows tr[data-code]").evaluateAll(nodes=>nodes.map(n=>n.dataset.code));
      const systemOrder=await order();
      const exitRS=page.locator('#exit-view th[data-secondary-sort="rs"] button');
      assert.equal(await page.locator('#rows tr[data-code="CONFIRM"] .watch-rs').textContent(),"—");
      await exitRS.click();
      assert.deepEqual(await order(),systemOrder,"Unresolved RS does not invent rank");
      releaseRS();
      await page.waitForFunction(()=>document.querySelector('#rows tr[data-code="CONFIRM"] .watch-rs')?.textContent==="90");
      assert.equal(rsRequests,1,"Direct Watch entry loads the shared RS source once");
      assert.deepEqual((await order()).slice(0,3),["ENDED","CONFIRM","DUAL"],"Late RS reapplies active manual sort");
      assert.equal(await page.locator('#exit-view th[data-secondary-sort="rs"]').getAttribute("aria-sort"),"descending");
      await exitRS.click();
      assert.deepEqual((await order()).slice(0,3),["DUAL","CONFIRM","ENDED"]);
      assert.equal(await page.locator('#rows tr[data-code="NOOBS"] .watch-rs').textContent(),"N/A");
      await exitRS.click();
      assert.deepEqual(await order(),systemOrder,"Third RS click restores authoritative event-first order");
      for(const button of await page.locator("#exit-view thead th:not([data-secondary-sort='rs']) button:visible").all()){
        await button.click();
        assert.equal(await button.locator("..").getAttribute("aria-sort"),"ascending");
        await button.click();
        assert.equal(await button.locator("..").getAttribute("aria-sort"),"descending");
        await page.locator("#exit-reset").click();
        assert.deepEqual(await order(),systemOrder);
      }
      // Same resident dual-view interaction; Industry never adopts the stock sort.
      await exitRS.click();
      const sortedExit=await order();
      if (width === 1680) await assertDesktopListHeight(page,"#list-shell");
      const exitToggle=page.locator('#exit-view [data-action="toggle-view"]');
      await exitToggle.click();
      assert.equal(await page.locator("#exit-reset").isVisible(),false);
      const exitGroups=page.locator("#exit-view .industry-group-toggle");
      assert.deepEqual(await exitGroups.evaluateAll(nodes=>nodes.map(n=>n.dataset.industry)),["Software","Unclassified"]);
      await exitGroups.first().click();
      const exitIndustryRows=page.locator('#exit-view .industry-group-body:not([hidden]) tr[data-code]');
      assert.deepEqual(await exitIndustryRows.evaluateAll(nodes=>nodes.map(n=>n.dataset.code)),["ENDED","CONFIRM","DUAL","NOOBS"]);
      assert.equal(await page.locator("#exit-view .industry-stock-table th button").count(),0);
      await exitIndustryRows.first().click();
      assert.equal(await exitIndustryRows.first().getAttribute("aria-selected"),"true");
      if (width === 1680) await assertDesktopListHeight(page,"#exit-view [data-industry-list]");
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
      await exitToggle.click();
      assert.deepEqual(await order(),sortedExit);
      assert.equal(await page.locator("#exit-reset").isVisible(),true);
      await exitToggle.click();
      assert.equal(await exitGroups.first().getAttribute("aria-expanded"),"true");
      assert.equal(await exitIndustryRows.first().getAttribute("aria-selected"),"true");
      await exitToggle.click();
      await page.locator("#exit-reset").click();
      assert.deepEqual(await order(),systemOrder);
      assert.equal(await page.locator("#confirmed-count").innerText(),"3");
      assert.equal(await page.locator("#reclaimed-count").innerText(),"3");
      assert((await page.locator("#rows tr").first().innerText()).includes("CONFIRM"),
        "Verified event comes before ordinary Pending");
      const ended=page.locator('#rows tr[data-code="ENDED"]');
      assert.equal(await page.locator("#rows tr[data-code]").last().getAttribute("data-code"),"ENDED",
        "Ended trends must sort after active observations");
      assert((await ended.innerText()).includes("Trend Ended"));
      assert((await ended.innerText()).includes("Old trend ended"));
      assert(!(await ended.innerText()).includes("confirmation pending"));
      await ended.click();
      const endedDetails=width<=760?page.locator(".watch-detail-row"):page.locator("#selected");
      assert((await endedDetails.innerText()).includes("Confirmed week 2026-11-02; observed week 2026-11-02"));
      const confirm=page.locator('#rows tr[data-code="CONFIRM"]');
      assert((await confirm.locator("td").nth(4).textContent()).includes("1W"),
        "Lost → Confirm uses verified calendar weeks, even when mobile hides secondary columns");
      assert((await page.locator('#rows tr[data-code="NOFIRST"]').innerText()).includes("Ceiling Lost"),
        "A generic Ceiling loss cannot be labeled as a first pullback");
      assert((await page.locator('#rows tr[data-code="PRIORRECLAIM"]').innerText()).includes("PB unverified"),
        "An old first confirmation blocks promoting a later reclaim to a first-pullback signal");
      assert(!(await page.locator('#rows tr[data-code="BLOCKED"]').innerText()).includes("Pending Confirmed"),
        "Historical blocked confirmation is not a new event");
      assert((await page.locator('#rows tr[data-code="RETURNED"]').innerText()).includes("Returned"),
        "Returned remains a lifecycle fact");
      const pendingRow=page.locator('#rows tr[data-code="NOOBS"]');
      const pendingCellText=await pendingRow.innerText();
      assert(pendingCellText.includes("No Data"),"Unobserved member is not a verified exit");
      if(width>=521)assert(pendingCellText.includes("NO DATA"),"Desktop shows NO DATA as exit reason");
      await pendingRow.click();
      const pendingDetail=width<=760?page.locator(".watch-detail-row"):page.locator("#selected");
      const pendingText=await pendingDetail.innerText();
      assert(pendingText.includes("Missing since: 2026-10-26"));
      assert(pendingText.includes("Pool: UNOBSERVED"));
      assert(pendingText.includes("No verified Pool Exit"));
      assert(!pendingText.includes("Exit observed:"));
      await page.locator('#rows tr[data-code="DEFEREXIT"]').click();
      const deferredDetail=width<=760?page.locator(".watch-detail-row"):page.locator("#selected");
      assert((await deferredDetail.innerText()).includes("Exit observed: 2026-11-02"),
        "Deferred exit is dated by first verified event, not the unobserved gap");
      const before=await confirm.boundingBox();
      await confirm.click();
      const after=await confirm.boundingBox();
      assert(before&&after&&Math.abs(before.height-after.height)<=1,
        "Selecting a row must not inflate the source table row");
      const details=width<=760?page.locator(".watch-detail-row"):page.locator("#selected");
      assert((await details.innerText()).includes("Lost → Confirm: 1 calendar week"));
      assert((await details.innerText()).includes("Original Ceiling"));
      assert((await details.innerText()).includes("Breakout · 2026-09-07"));
      await page.locator('#rows tr[data-code="SAMEWEEK"]').click();
      const sameWeekDetails=width<=760?page.locator(".watch-detail-row"):page.locator("#selected");
      assert((await sameWeekDetails.innerText()).includes("Lost and Confirm observed in same week; order unknown"));
      await page.locator('#rows tr[data-code="LATECONFIRM"]').click();
      const delayedDetails=width<=760?page.locator(".watch-detail-row"):page.locator("#selected");
      const delayedText=await delayedDetails.innerText();
      assert(delayedText.includes("First native pullback confirmation: 2026-10-30"));
      assert(delayedText.includes("Discovered in week 2026-11-02; not a new signal this week."));
      await page.locator('#rows tr[data-code="RECLAIM"]').click();
      const reclaimDetails=width<=760?page.locator(".watch-detail-row"):page.locator("#selected");
      assert((await reclaimDetails.innerText()).includes("Since qualified Lost: 1 calendar week"),
        "Unconfirmed observation shows age since the verified Lost, not time to an invented confirmation");
      await page.locator('[data-event-filter="PENDING_CONFIRMED"]').click();
      assert.equal(await page.locator("#rows tr[data-code]").count(),3);
      assert.equal(await page.locator('#rows tr[data-code="LATECONFIRM"]').count(),0,
        "Historical confirmation discovered in this week cannot count as a new signal");
      assert.equal(await page.locator('#rows tr[data-code="FAKECONFIRM"]').count(),0,
        "Confirmation without verified Lost stays out of first-pullback alerts");
      assert.equal(await page.locator("#confirmed").getAttribute("aria-pressed"),"true");
      await page.locator('[data-event-filter="CEILING_RECLAIMED"]').click();
      assert.equal(await page.locator("#rows tr[data-code]").count(),3);
      assert.equal(await page.locator('#rows tr[data-code="LATERRECLAIM"]').count(),1,
        "Retain a later reclaim if first Pending confirmation occurred after verified Lost");
      assert.equal(await page.locator('#rows tr[data-code="CENSORED"]').count(),0,
        "Without authoritative qualification, censored Lost cannot enter first-pullback alerts");
      assert.equal(await page.locator('#rows tr[data-code="PRIORRECLAIM"]').count(),0,
        "Reclaim after prior consumed confirmation is not a first-pullback event");
      assert.equal(await page.locator("#reclaimed").getAttribute("aria-pressed"),"true");
      await page.locator("#clear").click();
      await page.locator("#reason").selectOption("NO_CEILING");
      assert.equal(await page.locator("#rows tr[data-code]").count(),1);
      await page.locator('#rows tr[data-code="TESTX"]').click();
      const text=await (width<=760?page.locator(".watch-detail-row"):page.locator("#selected")).innerText();
      assert(text.includes(malicious),"HTML payload is escaped and readable in event timeline");
      assert.equal(await page.locator("img").count(),0,"Untrusted Watch event cannot materialize markup");
      assert.equal(await page.evaluate(()=>window.__xss),undefined);
      await page.locator("#reason").selectOption("ALL");
      await page.locator("#list-shell").focus();
      await page.keyboard.press("ArrowDown");
      assert.equal(await page.locator("#rows tr.is-selected").count(),1,"ArrowDown selects a visible ticker");
      assert.equal(await page.locator('#period option[value="midweek"]').evaluate(option=>option.disabled),true,
        "Stale Midweek cannot be selected");
      assert.equal(await page.locator("#period").inputValue(),"complete");
      assert((await page.locator("#asof").innerText()).includes("COMPLETE · Midweek unavailable/stale"),
        "The selected period and displayed snapshot are both Complete");
      assert.equal(await page.locator("#rows tr[data-code]").count(),17);
      assert.equal(await page.locator('#rows tr[data-code="OLD"]').count(),0);
      const visibleColumns=await page.locator("#list-shell .watch-table thead th").evaluateAll(nodes=>nodes.filter(n=>getComputedStyle(n).display!=="none").length);
      assert.equal(visibleColumns,width>=521?6:width>=360?5:4,
        "Watch must allocate widths before removing columns at "+width+"px");
      const dims=await page.evaluate(()=>{
        const shell=document.getElementById("list-shell");
        const table=document.querySelector("#list-shell .watch-table");
        return {body:document.documentElement.scrollWidth,viewport:innerWidth,
          shellWidth:shell.clientWidth,shellScroll:shell.scrollWidth,
          tableWidth:table.getBoundingClientRect().width,
          offenders:Array.from(document.querySelectorAll("body *")).filter(node=>{
            const b=node.getBoundingClientRect();return b.width>0&&b.right>innerWidth+2;
          }).slice(0,8).map(node=>node.tagName.toLowerCase()+"."+node.className)};
      });
      assert(dims.body<=dims.viewport+1,"Watch page-wide overflow at "+width+"px: "+JSON.stringify(dims));
      assert(dims.shellScroll<=dims.shellWidth+1,"Watch table scrolls sideways at "+width+"px: "+JSON.stringify(dims));
      // Save a real selected row and non-zero nested scroll before leaving.
      if(await ended.getAttribute("aria-selected")!=="true")await ended.click();
      assert.equal(await ended.getAttribute("aria-selected"),"true");
      const exitScroll=await page.locator("#list-shell").evaluate(el=>{el.scrollTop=el.scrollHeight;return el.scrollTop});
      const outerScroll=await page.evaluate(()=>{window.scrollTo(0,document.documentElement.scrollHeight);return scrollY});
      if(width<=760){
        const detail=await page.locator(".watch-detail-row").boundingBox();
        const dock=await page.locator(".dock-items").boundingBox();
        assert(detail.y+detail.height<=dock.y+1,"Last expanded Watch detail must scroll clear above Dock");
      }
      if(width>760)await page.locator(".dock-handle").hover();
      await page.locator("#view-structure").click();
      assert.equal(await page.locator("#structure-rows tr[data-structure-code]").count(),2);
      const structureOrder=()=>page.locator("#structure-rows tr[data-structure-code]").evaluateAll(nodes=>nodes.map(n=>n.dataset.structureCode));
      const defaultStructure=await structureOrder();
      assert.deepEqual(defaultStructure,["NEAR","WAIT"]);
      const structureRS=page.locator('#structure-view th[data-secondary-sort="rs"] button');
      await structureRS.click();
      assert.deepEqual(await structureOrder(),["WAIT","NEAR"]);
      await page.locator("#structure-reset").click();
      assert.deepEqual(await structureOrder(),defaultStructure);
      for(const button of await page.locator("#structure-view thead th:not([data-secondary-sort='rs']) button:visible").all()){
        await button.click();
        assert.equal(await button.locator("..").getAttribute("aria-sort"),"ascending");
        await page.locator("#structure-reset").click();
        assert.deepEqual(await structureOrder(),defaultStructure);
      }
      await structureRS.click();
      if (width === 1680) await assertDesktopListHeight(page,"#structure-list-shell");
      const structureToggle=page.locator('#structure-view [data-action="toggle-view"]');
      await structureToggle.click();
      assert.equal(await page.locator("#structure-reset").isVisible(),false);
      const structureGroup=page.locator("#structure-view .industry-group-toggle").first();
      await structureGroup.click();
      if (width === 1680) await assertDesktopListHeight(page,"#structure-view [data-industry-list]");
      assert.deepEqual(await page.locator("#structure-view .industry-stock-table tr[data-code]").evaluateAll(nodes=>nodes.map(n=>n.dataset.code)),["WAIT","NEAR"]);
      await page.locator('#structure-view .industry-stock-table tr[data-code="WAIT"]').click();
      assert.equal(await page.locator('#structure-view .industry-stock-table tr[data-code="WAIT"]').getAttribute("aria-selected"),"true");
      await structureToggle.click();
      assert.deepEqual(await structureOrder(),["WAIT","NEAR"]);
      await page.locator("#structure-reset").click();
      assert.deepEqual(await structureOrder(),defaultStructure);
      assert((await page.locator("#structure-asof").innerText()).includes("2026-11-09 · MIDWEEK · Provisional"));
      const limitedRow=page.locator('#structure-rows tr[data-structure-code="WAIT"]');
      assert((await limitedRow.innerText()).includes("Awaiting Pool Entry *"),
        "Evidence-limited structure must be marked even without a current event");
      await limitedRow.click();
      assert((await page.locator("#structure-detail").innerText()).includes("frozen Ceiling $90.00"));
      assert((await page.locator("#structure-detail").innerText()).includes("Evidence limited"));
      await page.locator("#structure-state").selectOption("ALL");
      assert.equal(await page.locator("#structure-rows tr[data-structure-code]").count(),4);
      await page.locator('[data-structure-filter="NEAR_BREAKOUT"]').click();
      assert.equal(await page.locator("#structure-rows tr[data-structure-code]").count(),1);
      assert.equal(await page.locator('#structure-rows tr[data-structure-code="NEAR"]').count(),1);
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
      if(width>760)await page.locator(".dock-handle").hover();
      await page.locator("#view-exit").click();
      assert.equal(await page.locator("#rows tr.is-selected").getAttribute("data-code"),"ENDED");
      assert.equal(await page.locator("#list-shell").evaluate(el=>el.scrollTop),exitScroll);
      assert.equal(await page.evaluate(()=>scrollY),outerScroll);
      assert.equal(watchRequests,1,"Dock switching must share one Watch payload");
      assert.equal(rsRequests,1,"Dock switching must share one RS reference");
      if(width>760)await page.locator(".dock-handle").hover();
      await page.locator("#view-structure").click();
      assert.equal(await page.locator("#structure-state").inputValue(),"NEAR_BREAKOUT");
      assert.equal(await page.locator("#structure-rows tr[data-structure-code]").count(),1);
      assert((await page.locator("#asof").textContent()).includes("Midweek unavailable/stale"));
      assert.equal(errors.length,0,"Browser errors: "+errors.join(","));
      await page.close();
    }
    console.log("Watch event-first 1680/1360/1024/760/430/390/350/320 browser smoke passed");
  }finally{await browser.close()}
})().catch(error=>{console.error(error);process.exitCode=1}).finally(()=>server.kill());
