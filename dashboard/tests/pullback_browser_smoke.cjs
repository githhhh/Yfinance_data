"use strict";
const rsUrl = "**/data/rs_snapshot.json";
const {assertDesktopListHeight} = require("./desktop_list_height.cjs");
const assert=require("node:assert/strict");
const fs=require("node:fs"), http=require("node:http"), path=require("node:path");
const {chromium}=require("playwright");
const root=path.resolve("_site");
const serve=http.createServer((req,res)=>{
  const name=new URL(req.url,"http://127.0.0.1").pathname;
  const file=path.join(root,name==="/"?"index.html":name);
  const types={".html":"text/html",".js":"text/javascript",".css":"text/css",".json":"application/json"};
  if(!file.startsWith(root+path.sep)||!fs.existsSync(file)||!fs.statSync(file).isFile())return res.writeHead(404).end();
  res.setHeader("Content-Type",types[path.extname(file)]||"application/octet-stream");
  fs.createReadStream(file).pipe(res);
});
const waiting=Array.from({length:21},(_,i)=>"W"+i);
const fixture={
  default_period:"midweek",
  complete:{available:true,date:"2026-12-04",baseline_date:"2026-11-27",comparison_date:"2026-11-27",
    members:{pending:["PANW","TENB",...waiting],current:["PANW","TENB"],previous:["FROG"]},groups:[]},
  midweek:{available:true,date:"2026-12-10",baseline_date:"2026-12-04",comparison_date:"2026-12-09",
    // Frozen membership is authoritative even when old source taxonomy differs.
    members:{pending:["MGNI","U","TEST","NEW","OLD","S1","S2","S3",...waiting],
      current:["MGNI","NEW"],previous:["MGNI","U","TEST","OLD"]},groups:[]}
};
// Snapshot classifications intentionally disagree with rs-log names.
const frozen={MGNI:"Packaged Software",U:"Packaged Software",PANW:"Packaged Software",
  TENB:"Packaged Software",FROG:"Packaged Software",TEST:"Medical Equipment",
  NEW:"Major Banks",OLD:"Major Banks",S1:"Electronic Components",S2:"Electronic Components",S3:"Electronic Components"};
for(const code of waiting)frozen[code]="Packaged Software";
for(const view of [fixture.complete,fixture.midweek]){
  view.snapshot_industries=Object.fromEntries([...new Set([
    ...view.members.pending,...view.members.current,...view.members.previous
  ])].map(code=>[code,frozen[code]]));
}
const classes={MGNI:["Software",75],U:["Software",95],PANW:["Software",88],TENB:["Software",66],
  FROG:["Software",""],TEST:["Medical Specialties",30],NEW:["Banks",60],OLD:["Banks",50],
  S1:["Semiconductors",30],S2:["Semiconductors",29],S3:["Semiconductors",28]};
for(const code of waiting)classes[code]=["Software",20];
const reference={
  meta:{schema_version:1,market_session:"2026-12-10",generated_at:"2026-12-10T23:00:00Z",stock_count:Object.keys(classes).length,industry_count:4},
  stocks:Object.entries(classes).map(([code,[industry,rs]])=>[code,...Array(4).fill(rs===""?null:rs),industry]),
  industries:Object.entries({Software:85,Banks:91,"Medical Specialties":68,Semiconductors:99}).map(([name,rs])=>
    [name,rs,Object.keys(classes).filter(code=>classes[code][0]===name)])
};
async function main(){
  await new Promise(resolve=>serve.listen(0,"127.0.0.1",resolve));
  const url="http://127.0.0.1:"+serve.address().port+"/";
  const executablePath=process.env.CHROMIUM_EXECUTABLE||["/usr/bin/google-chrome","/usr/bin/chromium","/usr/bin/chromium-browser"].find(fs.existsSync);
  const browser=await chromium.launch(executablePath?{executablePath,headless:true,args:["--no-sandbox"]}:{channel:"chrome",headless:true});
  try{
    // Start from an unqualified URL, group frozen facts by reference industry,
    // and verify that a later visit to Pullback still initializes from cache.
    for (const width of [320,390,768,1024,1360]) {
      const page=await browser.newPage({viewport:{width,height:820},hasTouch:width<=760,isMobile:width<=760});
      const errors=[];
      page.on("pageerror",e=>errors.push(e.message));
      const snapshot={default_period:"MIDWEEK",meta:{midweek_available:true,midweek_baseline_available:true,midweek_snapshot_date:"2026-12-10"},
        views:{weekend:{rows:[]},midweek:{rows:[
          {code:"MGNI",signal:true,review_data_available:false,review_b_active:true,review_b_status:"ACTIONABLE",review_b_entry_valid:true},
          {code:"U",bf_watch_active:true},{code:"PANW",signal:true,review_b_active:true,review_b_status:"UNCONFIRMED"},
          {code:"TENB",signal:false},{code:"NEW",signal:true,review_a_active:true,ibd_entry_status:"UNCONFIRMED"}
        ]}},ui:{flow_meta:{},status_meta:{},setup_options:[]}};
      snapshot.meta.complete_snapshot_date="2026-12-04";
      snapshot.industry={start:"2026-12-04",end:"2026-12-10",base:["MGNI","U","PANW","FROG"],
        current:["MGNI","U","PANW","TENB","NEW"],industries:{},issues:[],
        wtd:{MGNI:4,U:-2,FROG:0,TENB:90,NEW:80}};
      await page.route(rsUrl,r=>r.fulfill({json:reference}));
      await page.route("**/data/dashboard.json",r=>r.fulfill({json:snapshot}));
      let attempts=0;
      await page.route("**/data/pullback_confirm.json",r=>r.fulfill(
        width===390 && ++attempts===1 ? {status:503} : {json:fixture}));
      await page.route("**/data/pool_exit_watch.json",r=>r.fulfill({json:{dates:{},available:false,complete:[],midweek:[],
        structure:{status:"AVAILABLE",meta:{snapshot_date:"2026-12-10"},rows:["U","S1"].map(code=>({code,default_visible:true,state:"AWAITING_BREAKOUT"}))}}}));
      await page.goto(url);
      const home=page.locator("#overview");
      const toggle=home.locator('[data-industry="Software"]');
      await toggle.waitFor({timeout:6000});
      assert.equal(await home.locator("[data-summary],input").count(),0);
      if(width===390){
        assert.match(await home.innerText(),/Unavailable.*Weekly/);
        await page.locator("#view-pullback").click();
        await page.locator('#pullback-view [data-industry="Software"]').waitFor({timeout:6000});
        await page.locator("#view-industry").click();
        await home.waitFor({state:"visible"});
        await page.waitForFunction(()=>!document.getElementById("overview-status").innerText.includes("Weekly"));
        assert.equal(attempts,2);
      }
      const headers=home.locator(".sector-head button");
      assert.deepEqual(await headers.allTextContents(),["Industry","RS","Stocks","Near","Unconfirmed","Actionable","Daily","Weekly","Recovery","WTD","Up"]);
      await home.locator("#overview-help").click();
      assert.match(await home.locator("#overview-guide").innerText(),/中位数/);
      await home.locator("#overview-help").click();
      assert.deepEqual(await toggle.locator(".metric").allTextContents(),["RS 85","26","1","1","1","—","1","—","0.00%","1/3*"]);
      await toggle.click();
      const aligned=await home.evaluate(el=>{
        const boxes=selector=>[...el.querySelectorAll(selector)].map(n=>n.getBoundingClientRect());
        const aligned=(a,b)=>a.length===b.length && a.every((rect,i)=>
          rect.width>0 && Math.abs(rect.left-b[i].left)<2 && Math.abs(rect.right-b[i].right)<2);
        return aligned(boxes(".sector-head > div"),boxes('.industry-group-toggle[aria-expanded="true"] > span')) &&
          aligned(boxes(".industry-group-body:not([hidden]) th"),
            boxes(".industry-group-body:not([hidden]) tbody tr:first-child > td"));
      });
      assert.ok(aligned,"Industry column alignment at "+width);
      const table=home.locator(".industry-group-body:not([hidden]) table");
      const first=()=>table.locator("tr[data-code]").first().getAttribute("data-code");
      assert.equal(await first(),"U");
      assert.equal(await table.locator("tr[data-code]").count(),26);
      assert.match(await table.locator('tr[data-code="FROG"]').innerText(),/Base/);
      assert.match(await table.locator('tr[data-code="TENB"]').innerText(),/New/);
      await table.locator("th button").last().click();
      assert.equal(await first(),"TENB");
      await headers.last().click();
      assert.equal(await home.locator(".industry-group-toggle").first().getAttribute("data-industry"),"Software");
      await headers.nth(5).click();
      assert.equal(await home.locator(".industry-group-toggle").first().getAttribute("data-industry"),"Software");
      assert.equal(await first(),"TENB");
      await table.locator('tr[data-code="MGNI"]').click();
      assert.match(await table.locator(".industry-detail-row").innerText(),/Weekend price unavailable/);
      assert.equal(await table.locator('tr[data-code="MGNI"] td').nth(5).textContent(),"Confirm");
      assert.ok(await home.evaluate(el=>[el,...el.querySelectorAll(".industry-list,.sector-grid,.industry-group-toggle,table")].every(n=>n.scrollWidth<=n.clientWidth+1)));
      await table.locator(".industry-detail-row button").filter({hasText:"Weekly"}).click();
      await page.locator('#pullback-view [data-view-stock] tr[data-code="MGNI"]').waitFor({timeout:6000});
      await page.goBack();
      await home.waitFor({state:"visible",timeout:6000});
      assert.equal(await page.locator("#pullback-view [data-view-stock] tr.selected").count(),0);
      assert.equal(await page.locator("#pullback-view [data-view-stock]").evaluate(el=>el.hidden),true);
      assert.equal(await first(),"TENB");
      assert.equal(await table.locator("tr.selected").getAttribute("data-code"),"MGNI");
      await toggle.click();
      assert.equal(await home.locator(".industry-detail-row").count(),0);
      await toggle.click();
      assert.equal(await table.locator("tr.selected").count(),0);
      await table.locator('tr[data-code="U"]').click();
      await table.locator(".industry-detail-row button").filter({hasText:"Structure"}).click();
      const structure=page.locator("#structure-view");
      await structure.locator('th[data-secondary-sort="rs"] button').click();
      await structure.locator('[data-action="toggle-view"]').click();
      await structure.locator('[data-industry="Software"]').click();
      await structure.locator('.sector-head button').first().click();
      await page.locator("#inspection-bar button").click();
      await home.waitFor({state:"visible",timeout:6000});
      assert.equal(await structure.locator('[data-industry="Software"]').getAttribute("aria-expanded"),"false");
      assert.equal(await structure.locator('.sector-head > div').nth(1).getAttribute("aria-sort"),"descending");
      assert.equal(await structure.locator('th[data-secondary-sort="rs"]').getAttribute("aria-sort"),"none");
      snapshot.default_period="WEEKEND";
      await page.route("**/data/pool_exit_watch.json",r=>r.fulfill({json:{
        available:true,dates:{complete:"2026-12-04"},midweek:[],
        complete:[{code:"U",phase:"AWAITING_DATA"},{code:"MGNI",phase:"OBSERVING"},
          {code:"PANW",phase:"RETURNED"},{code:"TENB",phase:"TREND_ENDED"}]
      }}));
      snapshot.views.weekend.rows=[{code:"U",signal:false}];
      snapshot.industry={start:"2026-12-04",end:"2026-12-04",base:["U"],current:["U"],
        industries:{U:"Frozen Software"},issues:[],wtd:{}};
      await page.reload();
      await home.locator('[data-industry="Frozen Software"]').click({timeout:6000});
      assert.match(await home.locator("#overview-status").innerText(),/Exit · No Data 1\/3/);
      const exitCell=code=>home.locator('tr[data-code="'+code+'"] td').nth(6).textContent();
      assert.equal(await exitCell("U"),"No Data");
      assert.equal(await exitCell("MGNI"),"Watching");
      assert.equal(await exitCell("PANW"),"Returned");
      assert.equal(await headers.count(),9);
      assert.equal(await home.locator(".industry-group-body:not([hidden]) th").count(),8);
      assert.doesNotMatch(await home.innerText(),/Midweek|WTD/);
      assert.match(await home.innerText(),/Complete.*Dec 4, 2026/);
      assert.deepEqual(errors,[]);
      await page.close();
    }

    // The previous flex-wrap moved Help to a different line as counts changed.
    const mobile=await browser.newPage({viewport:{width:393,height:852},isMobile:true,hasTouch:true});
    await mobile.route(rsUrl,route=>route.fulfill({json:reference}));
    await mobile.route("**/data/pullback_confirm.json",route=>route.fulfill({json:fixture}));
    await mobile.goto(url+"#pullback");
    const header=mobile.locator("#pullback-view .watch-heading");
    await header.locator('[data-action="toggle-view"]').waitFor();
    for(const width of [320,360,375,390,393,430,520,760]){
      await mobile.setViewportSize({width,height:852});
      let initial;
      for(const counts of [["1","376"],["18","234"],["—","—"]]){
        const layout=await header.evaluate((el,[confirm,pending])=>{
          el.querySelector("[data-status=confirm]").textContent="Confirm "+confirm;
          el.querySelector("[data-status=pending]").textContent="Pending "+pending;
          const box=selector=>{
            const node=el.querySelector(selector), r=node.getBoundingClientRect();
            return [Math.round(r.x),Math.round(r.y+r.height/2),Math.round(r.right),node.scrollWidth-node.clientWidth];
          };
          return ["h1","[data-help]","[data-action=toggle-view]","[data-frame=daily]","[data-frame=weekly]",
            "[data-pullback-period]","[data-status=confirm]","[data-status=pending]"].map(box);
        },counts);
        for(const row of [layout.slice(0,3),layout.slice(3)]){
          assert.ok(row.every(([x,y,right,overflow],i)=>Math.abs(y-row[0][1])<=1 && overflow<=1 &&
            x>=(i?row[i-1][2]:0) && right<=width),width+"px "+JSON.stringify(row));
        }
        initial ??= layout.slice(0,3);
        assert.deepEqual(layout.slice(0,3),initial);
      }
    }
    await mobile.setViewportSize({width:393,height:852});
    for(const period of ["complete","midweek"]){
      await header.locator("[data-pullback-period]").selectOption(period);
      const caption=await header.locator(".watch-filter").evaluate(el=>getComputedStyle(el,"::before").content);
      assert.equal(JSON.parse(caption).toLowerCase(),period);
    }
    await header.locator("[data-help]").click();
    await mobile.locator("#pullback-view [data-guide]").waitFor();
    await mobile.close();
    for(const width of [320,390,760,1360]){
      const page=await browser.newPage({viewport:{width,height:760}});
      const errors=[];page.on("pageerror",error=>errors.push(String(error)));
      let poolRequests=0,rsRequests=0,releaseRS;
      const rsGate=new Promise(resolve=>{releaseRS=resolve});
      page.on("request",r=>{if(r.url().endsWith("/data/dashboard.json"))poolRequests++});
      await page.route(rsUrl,async route=>{
        rsRequests++;await rsGate;return route.fulfill({json:reference});
      });
      await page.route("**/data/pullback_confirm.json",route=>route.fulfill({json:fixture}));
      await page.goto(url+"#pullback");
      const panel=page.locator("#pullback-view"), period=panel.locator("[data-pullback-period]"), allPending=panel.locator("[data-status=pending]");
      const group=name=>panel.locator(".industry-group").filter({has:page.locator('.industry-group-toggle[data-industry="'+name+'"]')});
      const software=group("Software"), waitingGroup=group("Semiconductors"), banks=group("Banks");
      const codes=card=>card.locator("tr[data-code]").evaluateAll(nodes=>nodes.map(n=>n.dataset.code));
      const groupOrder=()=>panel.locator(".industry-group-toggle").evaluateAll(nodes=>nodes.map(n=>n.dataset.industry));
      // No external response yet: the original snapshot industries and facts
      // must already be available, including in the Stock view.
      const snapshotSoftware=group("Packaged Software");
      await snapshotSoftware.locator(".industry-group-toggle").waitFor();
      assert.deepEqual(await groupOrder(),["Major Banks","Medical Equipment","Packaged Software"]);
      assert.deepEqual(await snapshotSoftware.locator(".pullback-metric").allTextContents(),["Pending 23","Confirm 2 → 1"]);
      assert.ok((await panel.locator("[data-secondary-rs-info]").textContent()).includes("Snapshot industries"));
      await snapshotSoftware.locator(".industry-group-toggle").click();
      assert.deepEqual(await codes(snapshotSoftware),["MGNI","U"]);
      assert.equal(await snapshotSoftware.locator(".industry-group-rs").textContent(),"RS N/A");
      await panel.locator('[data-action="toggle-view"]').click();
      assert.equal(await panel.locator('[data-view-stock] tr[data-code="MGNI"] td:last-child').textContent(),"Packaged Software");
      await panel.locator('[data-action="toggle-view"]').click();
      releaseRS();
      await software.locator(".industry-group-toggle").waitFor();
      assert.ok(!(await panel.locator("[data-secondary-rs-info]").textContent()).includes("Snapshot industries"));
      assert.equal(poolRequests,0);
      assert.deepEqual(await groupOrder(),["Banks","Software","Medical Specialties"]);
      assert.deepEqual(await software.locator(".pullback-metric").allTextContents(),["Pending 23","Confirm 2 → 1"]);
      assert.deepEqual(await banks.locator(".pullback-metric").allTextContents(),["Pending 2","Confirm 1 · +1 −1"]);
      assert.equal(await group("Medical Specialties").locator(".pullback-metric").last().textContent(),"Confirm 1 → 0");
      assert.equal(await panel.locator("[data-pullback-date]").textContent(),"2026-12-09 → 2026-12-10 · Pending baseline 2026-12-04");
      await allPending.click();
      assert.deepEqual(await groupOrder(),["Semiconductors","Banks","Software","Medical Specialties"]);
      await waitingGroup.locator(".industry-group-toggle").click();
      assert.deepEqual(await codes(waitingGroup),["S1","S2","S3"]);
      await panel.locator("[data-status=confirm]").click();
      await software.locator(".industry-group-toggle").click();
      assert.deepEqual(await codes(software),["U","MGNI"]);
      assert.ok(await software.locator("th button").count() >= 3);
      await software.locator('tr[data-code="MGNI"]').click();
      if (width === 1360) await assertDesktopListHeight(page,"#pullback-view [data-industry-list]");
      if (width === 390) assert(await panel.locator("[data-industry-list]").evaluate(el =>
        Math.abs(parseFloat(getComputedStyle(el).maxHeight) - innerHeight*.58) <= 1));
      const toggle=panel.locator('[data-action="toggle-view"]');
      await toggle.click();
      assert.equal(await allPending.isVisible(),true);
      const stock=panel.locator("[data-view-stock]");
      const weeklyDetail=panel.locator("[data-pb-detail]");
      await stock.locator('tr[data-code="MGNI"]').click();
      assert.equal(await weeklyDetail.isVisible(),width<=760);
      if(width<=760) assert.match(await weeklyDetail.innerText(),/Software/);
      await stock.locator('tr[data-code="MGNI"]').click();
      const defaultOrder=await codes(stock);
      assert.deepEqual(defaultOrder,["MGNI","NEW","OLD","TEST","U"]);
      if (width === 1360) await assertDesktopListHeight(page,"#pullback-view [data-view-stock]");
      for(const button of await stock.locator("thead button:visible").all()){
        await button.click();
        assert.notEqual(await button.locator("..").getAttribute("aria-sort"),"none");
        const first=await button.locator("..").getAttribute("aria-sort");
        await button.click();
        assert.equal(await button.locator("..").getAttribute("aria-sort"),first==="ascending"?"descending":"ascending");
        await button.click();
        assert.equal(await button.locator("..").getAttribute("aria-sort"),"none");
        assert.deepEqual(await codes(stock),defaultOrder);
      }
      await stock.locator('[data-secondary-sort="rs"] button').click();
      assert.deepEqual(await codes(stock),["U","MGNI","NEW","OLD","TEST"]);
      await toggle.click();
      assert.equal(await panel.locator("[data-pullback-reset]").count(),0);
      assert.equal(await software.locator(".industry-group-toggle").getAttribute("aria-expanded"),"true");
      assert.equal(await software.locator('tr[data-code="MGNI"]').getAttribute("aria-selected"),"true");
      await toggle.click();
      assert.deepEqual(await codes(stock),["U","MGNI","NEW","OLD","TEST"]);
      await toggle.click();
      for(const target of ["pool","pullback"]){
        if(width>760)await page.locator(".dock-handle").hover();
        await page.locator("#view-"+target).click();
        await page.locator('[data-dashboard-view="'+target+'"]').waitFor();
      }
      assert.equal(rsRequests,1);
      assert.equal(await allPending.getAttribute("aria-pressed"),"false");
      assert.equal(await software.locator(".industry-group-toggle").getAttribute("aria-expanded"),"true");

      assert.equal(await waitingGroup.count(),0);
      await period.selectOption("complete");
      assert.equal(await software.locator(".pullback-metric").last().textContent(),"Confirm 1 → 2");
      await panel.locator("[data-status=confirm]").click();
      await software.locator(".industry-group-toggle").click();
      assert.deepEqual(await codes(software),["PANW","TENB","FROG"]);
      assert.equal(await software.locator('tr[data-code="FROG"] td:nth-child(2)').textContent(),"N/A");
      await period.selectOption("midweek");
      assert.equal(await software.locator(".industry-group-toggle").getAttribute("aria-expanded"),"true");
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
      assert.deepEqual(errors,[]);
      await page.close();
    }
    for(const width of [320,390,1360]){
      const page=await browser.newPage({viewport:{width,height:760}});
      const errors=[];
      page.on("pageerror",error=>errors.push(error.message));
      const data=structuredClone(fixture);
      const facts={trigger:147.34,depth:-13.25,gain:73.06,length:4,dry:1,peak_date:"2026-12-04",
        start_date:"2026-11-25",high_date:"2026-12-03",confirm_date:"2026-12-10",to_trigger:-1.32};
      data.daily={midweek:{available:true,date:"2026-12-10",snapshot_industries:{LSCC:"Semis"},
        members:{pending:["LSCC"],current:["LSCC"],previous:null},facts:{LSCC:{rs:93,confirm:facts,pending:{...facts,peak_date:facts.high_date}}}}};
      data.midweek.available=false;
      data.lines={midweek:{LSCC:{distance:2,age:0}}};
      data.daily.midweek.industry_rs={Semis:94};
      data.daily.midweek.members.previous=["OLD"];
      if(width===1360){
        await page.route(rsUrl, route=>route.fulfill({json:{
          meta:{schema_version:1,market_session:"2026-12-11",generated_at:"2026-12-11T23:00:00Z",stock_count:1,industry_count:1},
          stocks:[["LSCC",77,77,77,77,"Other"]],industries:[["Other",11,["LSCC"]]]
        }}));
      }else await page.route(rsUrl,route=>route.fulfill({status:503}));
      await page.route("**/data/pullback_confirm.json",route=>route.fulfill({json:data}));
      await page.goto(url+"#pullback");
      const panel=page.locator("#pullback-view");
      if(width===1360)await page.waitForFunction(()=>window.BFIndustryRS.sourceDate()==="2026-12-11");
      const row=panel.locator('[data-view-stock] tr[data-code="LSCC"]');
      await row.waitFor();
      const detail=panel.locator("[data-pb-detail]");
      const tableTop=()=>panel.locator("[data-view-stock]").evaluate(el=>el.getBoundingClientRect().top);
      const top=await tableTop();
      await row.click();
      assert.equal(await tableTop(),top);
      const summary=await detail.innerText();
      assert.match(summary,/Semis/);
      assert.match(summary,/Rise 11\/25 → 12\/03/);
      assert.match(summary,/Peak Close 12\/04/);
      assert.match(summary,/Trigger 147\.34/);
      assert.doesNotMatch(summary,/RS 52W|Gain|Depth|Dry|HIGH|73\.06|13\.25/);
      assert.equal(summary.includes("Confirm 12/10"),width<=760);
      assert.ok(await detail.evaluate(el=>el.scrollWidth<=el.clientWidth+1));
      await row.click();
      assert.equal(await detail.textContent(),"");
      assert.equal(await tableTop(),top);
      await panel.locator("[data-view-stock]").press("ArrowDown");
      assert.equal(await detail.innerText(),summary);
      assert.equal(await tableTop(),top);
      assert.match(await panel.locator("[data-frame=daily]").getAttribute("title"),/短期回撤/);
      assert.match(await panel.locator("[data-frame=weekly]").getAttribute("title"),/行业修复/);
      await panel.locator("[data-help]").click();
      assert.match(await panel.locator("[data-guide]").innerText(),/恢复默认顺序/);
      await panel.locator("[data-help]").click();
      const positions=()=>panel.locator(".watch-toolbar button").evaluateAll(nodes=>
        nodes.map(n=>[n.offsetLeft,n.offsetTop,n.offsetWidth,n.offsetHeight]));
      const before=await positions();
      const gain=panel.locator('[data-secondary-sort="gain"] button');
      for(let i=0;i<3;i++){
        await gain.click();
        assert.deepEqual(await positions(),before);
        const offsets=await panel.locator(".pullback-stock-table").evaluate(table=>
          [...table.querySelectorAll("th")].map((th,i)=>{
            const label=th.querySelector(".secondary-sort-label").getBoundingClientRect();
            const cell=table.tBodies[0].rows[0].cells[i].getBoundingClientRect();
            return i ? Math.abs(label.x+label.width/2-cell.x-cell.width/2) : 0;
          }));
        assert.ok(offsets.every(x=>x<1),JSON.stringify(offsets));
      }
      assert.equal(await panel.locator("[data-status=confirm]").textContent(),"Confirm 1");
      assert.equal(await panel.locator("[data-view-stock] tr[data-code]").count(),1);
      assert.match(await row.textContent(),/93HIGH.*73.06%.*13.25%/);
      assert.equal(await row.locator(".pb-dry").textContent(),"1/3");
      assert.match(await panel.locator("[data-pb-detail]").textContent(),/147.34/);
      await panel.locator("[data-status=pending]").click();
      assert.equal(await row.locator(".pb-to_trigger").textContent(),"-1.32%");
      assert.equal(await detail.textContent(),"");
      await row.click();
      assert.equal((await detail.innerText()).includes("RS 52W HIGH"),width<=760);
      assert.ok(await row.locator(".pb-to_trigger").isVisible());
      assert.equal(await row.locator(".pb-line").isVisible(),width>760);
      assert.ok(await panel.locator("[data-secondary-sort=to_trigger] button").isVisible());
      assert.doesNotMatch(await detail.innerText(),/Peak Close/);
      await panel.locator('[data-action="toggle-view"]').click();
      await panel.locator(".industry-group-toggle").click();
      const industryRow=panel.locator('.industry-stock-table tr[data-code="LSCC"]');
      assert.ok(await industryRow.locator(".pb-to_trigger").isVisible());
      const distanceHeader=panel.locator(".industry-stock-table th:last-child button");
      await distanceHeader.click();
      assert.equal(await distanceHeader.locator("..").getAttribute("aria-sort"),"descending");
      assert.ok(await industryRow.evaluate(row=>row.scrollWidth<=row.clientWidth+1));
      const industryTop=await industryRow.evaluate(el=>el.getBoundingClientRect().top);
      await industryRow.click();
      assert.doesNotMatch(await detail.innerText(),/Semis/);
      assert.match(await detail.innerText(),/Trigger 147\.34/);
      assert.equal(await industryRow.evaluate(el=>el.getBoundingClientRect().top),industryTop);
      assert.equal(await panel.locator(".industry-stock-table .pb-rs").textContent(),"93");
      assert.equal(await panel.locator(".industry-stock-table .pb-dry").textContent(),"1/3");
      assert.equal(await panel.locator(".industry-group-rs").textContent(),"RS 94");
      assert.equal(await panel.locator(".pullback-metric").last().textContent(),"Confirm 1");
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
      await panel.locator("[data-frame=weekly]").click();
      assert.equal(await panel.locator("[data-status=confirm]").getAttribute("aria-pressed"),"true");
      assert.equal(await panel.locator("[data-pullback-period]").inputValue(),"midweek");
      await panel.locator("[data-frame=daily]").click();
      assert.equal(await panel.locator("[data-status=pending]").getAttribute("aria-pressed"),"true");
      assert.equal(await panel.locator(".industry-group-toggle").getAttribute("aria-expanded"),"true");
      await panel.locator("[data-pullback-period]").selectOption("complete");
      await panel.getByText("Daily unavailable",{exact:true}).waitFor();
      assert.equal(await panel.locator("tr[data-code]").count(),0);
      // One symbol can have a confirmation this week and a separate pending setup.
      await page.route("**/data/dashboard.json",r=>r.fulfill({json:{
        default_period:"MIDWEEK",meta:{midweek_available:true,midweek_snapshot_date:"2026-12-10"},
        views:{weekend:{rows:[]},midweek:{rows:[]}},ui:{flow_meta:{},status_meta:{},setup_options:[]}
      }}));
      await page.route("**/data/pool_exit_watch.json",r=>r.fulfill({status:503}));
      await page.goto(url+"#industry");
      const home=page.locator("#overview");

      await home.locator(".industry-group-toggle").click();
      assert.equal(await home.locator("tr[data-code]").count(),1);
      await home.locator("tr[data-code]").click();
      const actions=home.locator(".industry-detail-row button");
      assert.equal(await actions.count(),2);
      await actions.filter({hasText:"Pending"}).click();
      await row.waitFor();
      assert.equal(await panel.locator("[data-status=pending]").getAttribute("aria-pressed"),"true");
      assert.equal(await row.getAttribute("aria-selected"),"true");
      await page.goBack();
      await home.waitFor({state:"visible",timeout:6000});
      assert.equal(await panel.locator("[data-pullback-period]").inputValue(),"complete");
      assert.equal(await panel.locator("[data-view-stock]").evaluate(el=>el.hidden),true);
      assert.deepEqual(errors,[]);
      await page.close();
    }
    const page=await browser.newPage();
    await page.route(rsUrl,route=>route.fulfill({status:503}));
    await page.route("**/data/pullback_confirm.json",route=>route.fulfill({json:{default_period:"complete",
      complete:{available:false,date:"2026-12-04",groups:[],snapshot_industries:{},members:{pending:[],current:[],previous:null}},
      midweek:{available:true,date:"2026-12-10",groups:[],snapshot_industries:{WAIT:"Original Industry"},members:{pending:["WAIT"],current:[],previous:null}}
    }}));
    await page.goto(url+"#pullback");
    const panel=page.locator("#pullback-view");
    await panel.locator("[data-industry-list]").getByText("Comparison unavailable").waitFor();
    await panel.getByText("RS unavailable",{exact:true}).waitFor();
    await panel.locator("[data-pullback-period]").selectOption("midweek");
    await panel.locator("[data-industry-list]").getByText("No Confirm events").waitFor();
    await panel.locator("[data-status=pending]").click();
    const missing=panel.locator('.industry-group-toggle[data-industry="Original Industry"]');
    await missing.waitFor();
    await missing.click();
    await panel.locator('.industry-group-body tr[data-code="WAIT"]').waitFor();
    await page.close();

    // If only industry ratings fail, keep the available rs-log classification
    // and valid individual ratings. If neither file provides classification,
    // use the frozen taxonomy, still preserving the valid individual ratings.
    for(const hasClassification of [true,false]){
      const partial=await browser.newPage({viewport:{width:320,height:760}});
      const stocks=hasClassification?reference.stocks:reference.stocks.map(row=>[...row.slice(0,-1),""]);
      await partial.route(rsUrl,route=>route.fulfill({json:{...reference,stocks,industries:null}}));
      await partial.route("**/data/pullback_confirm.json",route=>route.fulfill({json:fixture}));
      await partial.goto(url+"#pullback");
      const pp=partial.locator("#pullback-view");
      await partial.waitForFunction(()=>document.querySelector("#pullback-view [data-secondary-rs-info]")?.textContent.includes("2026-12"));
      const expectedNames=hasClassification?["Banks","Medical Specialties","Software"]:["Major Banks","Medical Equipment","Packaged Software"];
      assert.deepEqual(await pp.locator(".industry-group-toggle").evaluateAll(nodes=>nodes.map(n=>n.dataset.industry)),expectedNames);
      assert.ok((await pp.locator(".industry-group-rs").allTextContents()).every(x=>x==="RS N/A"));
      const details=pp.locator(".industry-group").filter({has:partial.locator('.industry-group-toggle[data-industry="'+expectedNames[2]+'"]')});
      assert.deepEqual(await details.locator("tr[data-code]").evaluateAll(nodes=>nodes.map(n=>n.dataset.code)),["U","MGNI"]);
      assert.equal(await details.locator('tr[data-code="U"] td:nth-child(2)').textContent(),"95");
      assert.equal((await pp.locator("[data-secondary-rs-info]").textContent()).includes("Snapshot industries"),!hasClassification);
      await partial.close();
    }

    // Validate exact membership conservation on the built production payload,
    // including the unavailable-reference case (no invented industry rating).
    const live=JSON.parse(fs.readFileSync(path.join(root,"data/pullback_confirm.json"),"utf8"));
    const livePage=await browser.newPage({viewport:{width:320,height:760}});
    await livePage.route(rsUrl,route=>route.fulfill({status:503}));
    await livePage.goto(url+"#pullback");
    const lp=livePage.locator("#pullback-view");
    await lp.locator("[data-frame=weekly]").click();
    await livePage.waitForFunction(()=>document.querySelector("#pullback-view [data-secondary-rs-info]")?.textContent.startsWith("RS unavailable"));
    for(const kind of ["complete","midweek"]){
      const view=live[kind];if(!view.available)continue;
      await lp.locator("[data-pullback-period]").selectOption(kind);
      const {pending,current,previous}=view.members;
      assert.equal(pending.length,view.groups.reduce((n,g)=>n+g.pending_count,0));
      assert.equal(current.length,view.groups.reduce((n,g)=>n+g.count,0));
      if(previous!==null)assert.equal(previous.length,view.groups.reduce((n,g)=>n+g.previous_count,0));

      const expected=[...new Set([...current,...(previous||[])])].sort();
      assert.deepEqual((await lp.locator(".industry-stock-table tr[data-code]").evaluateAll(nodes=>nodes.map(n=>n.dataset.code))).sort(),expected);
      const names=[...new Set(expected.map(code=>view.snapshot_industries[code]))].sort((a,b)=>a.localeCompare(b));
      assert.deepEqual(await lp.locator(".industry-group-toggle").evaluateAll(nodes=>nodes.map(n=>n.dataset.industry)),names);
      assert.ok((await lp.locator(".industry-group-rs").allTextContents()).every(x=>x==="RS N/A"));
      for(const name of names){
        const index=names.indexOf(name);
        const group=lp.locator(".industry-group").nth(index);
        const inGroup=code=>view.snapshot_industries[code]===name;
        const before=previous===null?null:previous.filter(inGroup).length;
        const now=current.filter(inGroup).length;
        assert.equal(await group.locator(".pullback-metric").first().textContent(),"Pending "+pending.filter(inGroup).length);
        assert.equal((await group.locator("tr[data-code]").evaluateAll(nodes=>nodes.map(n=>n.dataset.code))).sort().join(","),expected.filter(inGroup).join(","));
        const confirm=(await group.locator(".pullback-metric").last().textContent());
        assert.ok(confirm.startsWith("Confirm "+(before!==null&&(kind==="complete"||before!==now)?before+" → "+now:now)));
      }
      await lp.locator("[data-status=pending]").click();
      assert.deepEqual((await lp.locator(".industry-stock-table tr[data-code]").evaluateAll(nodes=>nodes.map(n=>n.dataset.code))).sort(),[...pending].sort());
      await lp.locator("[data-status=confirm]").click();
      assert.ok(await livePage.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
    }
    await livePage.close();
  }finally{await browser.close()}
}
main().then(()=>console.log("Pullback browser flow passed")).catch(error=>{console.error(error);process.exitCode=1}).finally(()=>serve.close());
