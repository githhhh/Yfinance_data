"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../rs_runtime.js"), "utf8");
const stock = "Ticker,Percentile,1M_RS_Percentile,3M_RS_Percentile,6M_RS_Percentile,Industry\nA,90,80,70,60,Software";
const industry = "Industry,Percentile,Tickers\nSoftware,85,A";
const manifest = {schema_version: 1, market_session: "2026-12-09", generated_at: "2026-12-10T11:00:00Z", stock_count: 1, industry_count: 1};
function createContext() {
  const app = {addEventListener(){}, dispatchEvent(){}};
  const window = {addEventListener(){}, BFDashboardData: {
    whenPoolReady:()=>new Promise(()=>{}),
    whenReferenceReady:()=>new Promise(()=>{}),
  }};
  let current = {meta:manifest, stock, industry};
  let calls = [];
  const context = vm.createContext({
    window, document:{getElementById:id=>id==="app"?app:{},addEventListener(){}},
    requestAnimationFrame(){},
    MutationObserver: class {observe(){}},
    CustomEvent: class {},
    fetch: async url => {
      calls.push(url);
      let value;
      if (url.includes("/commits?")) value = [{sha:"test-sha",commit:{committer:{date:"2026-12-10T11:30:00Z"}}}];
      else if (url.endsWith("/rs_meta.json")) value = current.meta;
      else if (url.endsWith("/rs_stocks.csv")) value = current.stock;
      else if (url.endsWith("/rs_industries.csv")) value = current.industry;
      else throw Error("unexpected url: "+url);
      return {ok:value!==null,status:value===null?404:200,json:async()=>value,text:async()=>value};
    },
  });
  vm.runInContext(source.replace(/\}\)\(\);\s*$/, "window.testLoad = loadReference; })();"),context);
  return {window,get calls(){return calls}, update(input){current={...current,...input};calls=[]}};
}

(async()=>{
  const c=createContext();
  const api=c.window.BFIndustryRS;
  await c.window.testLoad();
  assert.equal(api.stockRS("A"),90);
  assert.equal(api.industryRS("Software"),85);
  assert.equal(api.sourceDate(),"2026-12-09","market session must not come from commit timestamp");
  assert(c.calls[0].includes("githhhh/rs-log/commits?path=output/rs_meta.json"));
  assert(c.calls.slice(1).every(url=>url.includes("/githhhh/rs-log/test-sha/output/")));
  assert.equal(c.calls.length,4);

  c.update({meta:{...manifest,stock_count:2}});
  await c.window.testLoad({preserve:true});
  assert.equal(api.stockRS("A"),90,"failed refresh preserves the last valid stock reference");
  assert.equal(api.stockReference().status,"error");

  c.update({meta:null});
  await c.window.testLoad();
  assert.equal(api.stockRS("A"),null,"missing manifest must not infer a fresh session");
  assert.equal(api.sourceDate(),null);

  c.update({meta:{...manifest,market_session:"2026-02-30"}});
  await c.window.testLoad();
  assert.equal(api.stockReference().status,"error");

  c.update({meta:{...manifest,industry_count:2}});
  await c.window.testLoad();
  assert.equal(api.stockRS("A"),90);
  assert.equal(api.industryRS("Software"),null,"do not display mismatched industry reference");
  assert.equal(api.status(),"error");
  console.log("Autonomous RS commit/date/count/failure contract passed");
})().catch(err=>{console.error(err);process.exitCode=1});
