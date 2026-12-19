"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const http = require("node:http");
const path = require("node:path");
const { chromium } = require("playwright");

const root = path.resolve("_site");
const serve = http.createServer((req, res) => {
  const name = new URL(req.url, "http://127.0.0.1").pathname;
  const file = path.join(root, name === "/" ? "index.html" : name);
  const types = {".html":"text/html", ".js":"text/javascript", ".css":"text/css", ".json":"application/json"};
  if (!file.startsWith(root + path.sep) || !fs.existsSync(file) || !fs.statSync(file).isFile()) {
    res.writeHead(404).end();
    return;
  }
  res.setHeader("Content-Type", types[path.extname(file)] || "application/octet-stream");
  fs.createReadStream(file).pipe(res);
});
const software = {
  sector: "Technology Services", industry: "Packaged Software", count: 1, previous_count: 2, pending_count: 24,
  tickers: [{code:"MGNI",change:""},{code:"U",change:"removed"}],
};
const fixture = {
  default_period:"midweek",
  complete:{available:true,date:"2026-12-04",baseline_date:"2026-11-27",comparison_date:"2026-11-27",groups:[
    {...software,count:2,previous_count:1,pending_count:21,tickers:[{code:"PANW",change:"current_week"},{code:"TENB",change:"current_week"},{code:"FROG",change:"previous_week"}]},
  ]},
  midweek:{available:true,date:"2026-12-10",baseline_date:"2026-12-04",comparison_date:"2026-12-09",groups:[
    software,
    {...software,industry:"Medical Specialties",count:0,previous_count:1,tickers:[{code:"TEST",change:"removed"}]},
    {...software,industry:"Semiconductors",count:0,previous_count:0,pending_count:3,tickers:[]},
    {...software,industry:"Major Banks",count:1,previous_count:1,tickers:[{code:"NEW",change:"added"},{code:"OLD",change:"removed"}]},
  ]},
};

async function main() {
  await new Promise(resolve => serve.listen(0, "127.0.0.1", resolve));
  const url = "http://127.0.0.1:" + serve.address().port + "/";
  const executablePath = process.env.CHROMIUM_EXECUTABLE
    || ["/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"].find(p => fs.existsSync(p));
  const browser = await chromium.launch(executablePath
    ? {executablePath, headless:true, args:["--no-sandbox"]} : {channel:"chrome", headless:true});
  try {
    for (const width of [320, 1360]) {
      const page = await browser.newPage({viewport:{width,height:760}, hasTouch:width===320});
      const errors=[];
      page.on("pageerror", error => errors.push(String(error)));
      let poolRequests=0, rsRequests=0;
      page.on("request",request=>{if(request.url().endsWith("/data/dashboard.json"))poolRequests++;});
      await page.route("**/repos/Fred6725/rs-log/commits?**", route => {
        rsRequests++;
        return route.fulfill({json:[{sha:"pullback-rs",commit:{committer:{date:"2026-12-11T00:00:00Z"}}}]});
      });
      await page.route("**/rs-log/pullback-rs/output/rs_stocks.csv", route => route.fulfill({
        body:"Ticker,Percentile,1M_RS_Percentile,3M_RS_Percentile,6M_RS_Percentile,Industry\nMGNI,75,75,75,75,Software\nU,95,95,95,95,Software\nPANW,88,88,88,88,Software\nTENB,66,66,66,66,Software"
      }));
      await page.route("**/rs-log/pullback-rs/output/rs_industries.csv", route => route.fulfill({
        body:'Industry,Percentile,Tickers\nSoftware,85,"MGNI,U,PANW,TENB"'
      }));
      await page.route("**/data/pullback_confirm.json", route => route.fulfill({json:fixture}));
      await page.goto(url + "#pullback");
      const panel = page.locator("#pullback-view");
      const period = panel.locator("[data-pullback-period]");
      const allPending = panel.locator("[data-pullback-all]");
      const software = panel.locator("details").filter({hasText:"Packaged Software"});
      await software.locator("summary").waitFor();
      assert.equal(poolRequests,0,"Direct Pullback entry must not initialize Pool");
      const groupOrder=()=>panel.locator("details summary > span:first-child").allTextContents();
      const defaultGroups=await groupOrder();
      for (const button of await panel.locator("[data-pullback-sort] button").all()){
        await button.click();
        assert.equal(await button.getAttribute("aria-pressed"),"true");
        await panel.locator("[data-pullback-reset]").click();
        assert.deepEqual(await groupOrder(),defaultGroups);
      }
      assert.equal(await software.locator(".pullback-count").textContent(), "2 → 1");
      assert.equal(await panel.locator("[data-pullback-date]").textContent(), "2026-12-09 → 2026-12-10 · Pending baseline 2026-12-04");
      assert.equal(await software.locator(".pullback-pending").textContent(), "24");
      assert.equal(await panel.locator("details").filter({hasText:"Medical Specialties"}).locator(".pullback-count").textContent(), "1 → 0");
      const waiting = panel.locator("details").filter({hasText:"Semiconductors"});
      assert.equal(await allPending.isChecked(), false);
      assert.equal(await waiting.count(), 0);
      assert.equal(await panel.locator("details").count(), 3);
      assert.equal(await panel.locator("details").filter({hasText:"Major Banks"}).locator(".pullback-count").textContent(), "1 · +1 −1");
      await allPending.check();
      assert.equal(await panel.locator("details").count(), 4);
      assert.equal(await waiting.locator(".pullback-pending").textContent(), "3");
      await waiting.locator("summary").click();
      assert.equal(await waiting.locator("li").textContent(), "No Confirm events");
      assert.equal(await software.locator("li:visible").count(), 0);
      await software.locator("summary").click();
      assert.deepEqual(await software.locator("li strong").allTextContents(), ["MGNI", "U"]);
      assert.equal(await software.getByText("Removed").count(), 1);
      await page.waitForFunction(()=>document.querySelector('[data-ticker="MGNI"] .pullback-rs')?.textContent==="75");
      const rs=software.locator('[data-secondary-sort="rs"] button');
      await rs.click();
      assert.deepEqual(await software.locator("li strong").allTextContents(), ["U", "MGNI"]);
      await rs.click();
      assert.deepEqual(await software.locator("li strong").allTextContents(), ["MGNI", "U"]);
      await rs.click();
      assert.deepEqual(await software.locator("li strong").allTextContents(), ["MGNI", "U"]);
      await rs.click();
      assert.deepEqual(await software.locator("li strong").allTextContents(), ["U", "MGNI"]);
      for (const target of ["pool","pullback"]) {
        if (width > 760) await page.locator(".dock-handle").hover();
        await page.locator(`#view-${target}`).click();
        await page.locator(`[data-dashboard-view="${target}"]`).waitFor();
      }
      assert.equal(await software.locator("li:visible").count(), 2, "expanded group remains resident");
      assert.deepEqual(await software.locator("li strong").allTextContents(), ["U", "MGNI"], "manual ticker sort survives Dock switching");
      assert.equal(rsRequests,1,"Pullback and Pool share one RS source");
      assert.equal(await period.inputValue(), "midweek");
      assert.equal(await allPending.isChecked(), true, "filter remains resident");
      await allPending.uncheck();
      assert.equal(await waiting.count(), 0);
      assert.equal(await software.locator("li:visible").count(), 2, "filter preserves expanded Confirm group");
      await period.selectOption("complete");
      assert.equal(await software.locator(".pullback-count").textContent(), "1 → 2");
      assert.equal(await software.locator(".pullback-pending").textContent(), "21");
      await software.locator("summary").click();
      assert.deepEqual(await software.locator("li strong").allTextContents(), ["PANW", "TENB", "FROG"]);
      assert.equal(await software.getByText("Prior week").count(), 1);
      assert.equal(await software.locator('[data-ticker="FROG"] .pullback-rs').textContent(),"N/A");
      await software.locator('[data-secondary-sort="rs"] button').click();
      assert.deepEqual(await software.locator("li strong").allTextContents(), ["PANW","TENB","FROG"]);
      assert.equal(await software.getByText("Removed").count(), 0);
      await period.selectOption("midweek");
      assert.equal(await software.locator("li:visible").count(), 2);
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth === innerWidth), "viewport overflow");
      assert.deepEqual(errors, []);
      await page.close();
    }
    const page = await browser.newPage();
    await page.route("**/repos/Fred6725/rs-log/commits?**", route => route.fulfill({status:503}));
    await page.route("**/data/pullback_confirm.json", route => route.fulfill({json:{
      default_period:"complete",
      complete:{available:false,date:"2026-12-04",comparison_date:null,groups:[]},
      midweek:{available:true,date:"2026-12-10",comparison_date:null,groups:[
        {...software,count:0,previous_count:null,pending_count:24,tickers:[]},
      ]},
    }}));
    await page.goto(url + "#pullback");
    await page.getByText("Comparison unavailable").waitFor();
    await page.getByText("RS unavailable").waitFor();
    await page.locator("[data-pullback-period]").selectOption("midweek");
    await page.getByText("No Confirm events").waitFor();
    assert.equal(await page.locator("#pullback-view details").count(), 0);
    await page.locator("[data-pullback-all]").check();
    assert.equal(await page.locator("#pullback-view details").count(), 1);
    await page.locator("#pullback-view details summary").click();
    await page.getByText("No Confirm events").waitFor();
    await page.close();

    // The built authority payload must also obey the display-only filter.
    const live = JSON.parse(fs.readFileSync(path.join(root, "data/pullback_confirm.json"), "utf8"));
    const livePage = await browser.newPage({viewport:{width:320,height:760}});
    await livePage.route("**/repos/Fred6725/rs-log/commits?**", route => route.fulfill({status:503}));
    await livePage.goto(url + "#pullback");
    const livePanel = livePage.locator("#pullback-view");
    const livePeriod = livePanel.locator("[data-pullback-period]");
    await livePanel.locator("[data-pullback-date]").waitFor();
    await livePage.waitForFunction(() => document.querySelector("[data-pullback-groups]").textContent !== "Loading Confirm events…");
    for (const kind of ["complete","midweek"]) {
      if (!live[kind].available) continue;
      await livePeriod.selectOption(kind);
      const expected = live[kind].groups.filter(group => group.count > 0 || group.previous_count > 0);
      assert.equal(await livePanel.locator("details").count(), expected.length);
      await livePanel.locator("[data-pullback-all]").check();
      assert.equal(await livePanel.locator("details").count(), live[kind].groups.length);
      await livePanel.locator("[data-pullback-all]").uncheck();
      assert.ok(await livePage.evaluate(() => document.documentElement.scrollWidth === innerWidth));
    }
    await livePage.close();
  } finally {
    await browser.close();
  }
}
main().then(() => console.log("Pullback browser flow passed")).catch(error => {
  console.error(error);
  process.exitCode = 1;
}).finally(() => serve.close());
