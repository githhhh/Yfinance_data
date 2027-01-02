"use strict";
const rsUrl = "**/data/rs_snapshot.json";
function softwareSnapshot(rows, scores, rank, members = rows) {
  return {
    meta: {schema_version:1,market_session:"2026-10-14",generated_at:"2026-10-14T23:00:00Z",
      stock_count:rows.length,industry_count:1},
    stocks: rows.map(({code}) => [code,...scores(code),"Software"]),
    industries: [["Software",rank,members.map(r=>r.code)]],
  };
}
const {assertDesktopListHeight} = require("./desktop_list_height.cjs");
// Real Chrome smoke with synthetic A/B data over the generated static site.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");
const fs = require("node:fs");
const { spawn } = require("node:child_process");
const path = require("node:path");
const net = require("node:net");

const port = 8765;
const root = path.resolve("_site");
const payload = JSON.parse(fs.readFileSync(path.join(root, "data/dashboard.json"), "utf8"));
const original = payload.views.midweek.rows[0] || payload.views.weekend.rows[0] || {};
function row(code, rest) {
  return { ...original, code, signal: true, review_watch_active: true,
    review_membership: "IN", bf_watch_active: false,
    ibd_entry_status: "ACTIONABLE", ibd_candidate_rule: "ceiling",
    ibd_candidate_price: 170, latest_close: 175,
    current_vs_ibd_candidate_pct: 2.94, base_duration_weeks: 22,
    base_depth_pct: -22, ceiling: 160,
    review_a_active: true, review_a_price: 170, review_a_pct: 2.94,
    review_a_zone: "ZONE", review_a_as_of: "2026-10-14",
    review_a_has_value_change: false, review_b_has_value_change: false,
    review_b_active: false, review_has_value_change: false,
    review_weekend_buy_point_change: "UNCHANGED", review_new_buy_point: false,
    // Keep synthetic events independent of whichever real stock leads today's payload.
    review_new_buy_point_zone: null, review_b_event: "",
    review_b_display_event: "", review_b_display_basis: null,
    review_a_event: "", review_a_week_event: "", review_a_focus_basis: null,
    review_membership_event: "", review_selected_price_event: "",
    review_change_label: "", review_buy_point_change_label: "",
    review_buy_point_priority: 9, ...rest };
}
const bOnly = row("BONLY", {
  pullback_dry_score: 1, pullback_duration_weeks: 4,
  review_b_active: true, review_b_price: 185, review_b_status: "UNCONFIRMED",
  review_b_rule: "pivot", review_b_close: 180, review_b_pct: -2.70,
  review_b_zone: "BELOW", review_b_event: "NEW BP",
  review_b_display_event: "NEW BP",
  review_b_date: "2026-10-14", review_b_entry_reason: "Volume not confirmed",
  review_b_details: {
    base_duration_weeks: 11, base_depth_pct: -12, ceiling: 181,
    pullback_dry_score: 3, pullback_pct: -8, pullback_duration_weeks: 2,
    ceiling_date: "2026-10-02", breakout_date: "2026-10-12",
    ibd_entry_close_position: 0.8, ibd_entry_breakout_range_ratio: 0.15,
    eps_yoy_growth: 40, dist_to_52w_high_pct: -1.3, volume_ratio: 1.5,
  },
  review_new_buy_point: true, review_new_buy_point_zone: "BELOW_BUY_POINT",
  review_has_value_change: true, review_b_has_value_change: true,
});
const returned = row("RETURNED", {
  review_selected_price_event: "BP CHANGED",
  review_a_active: true, review_b_active: false,
  review_a_has_value_change: false, review_b_has_value_change: false,
  review_has_value_change: true, review_a_event: "", review_a_week_event: "",
  review_weekend_buy_point_change: "UNCHANGED",
});
const revertedZone = row("REVERTZONE", {
  review_a_active:true, review_b_active:false,
  review_a_event:"BELOW → ZONE", review_a_week_event:"",
  review_a_has_value_change:true, review_has_value_change:true,
  review_weekend_buy_point_change:"UNCHANGED",
});
const aOnly = row("AWEEK", {
  ibd_entry_status: "UNCONFIRMED",
  review_membership: "OUT", review_a_has_value_change: true,
  review_has_value_change: true, review_a_event: "BELOW → ZONE",
  review_a_week_event: "EXT → ZONE",
  review_change_label: "BELOW → ZONE · OUT",
  review_buy_point_change_label: "BELOW → ZONE · OUT",
  review_weekend_buy_point_change: "ENTERED_BUY_ZONE",
  review_buy_point_priority: 0,
});
const belowOut = row("BELOWOUT", {
  ibd_entry_status: "BELOW_TRIGGER",
  review_membership: "OUT", review_a_active: true,
  review_a_has_value_change: true, review_has_value_change: true,
  review_a_event: "ZONE → BELOW",
  review_weekend_buy_point_change: "BELOW_BUY_POINT",
  review_buy_point_change_label: "ZONE → BELOW",
  review_buy_point_priority: 1,
});
const dual = row("DUAL", {
  review_membership: "OUT", review_a_active: true,
  review_a_event: "ZONE → EXT", review_a_has_value_change: true,
  review_b_active: true, review_b_status: "ACTIONABLE", review_b_entry_valid: true,
  review_b_display_event: "UNCONFIRMED → ACTIONABLE", review_b_has_value_change: true,
  review_b_price: 171, review_b_pct: 2.34, review_b_close: 175,
  review_has_value_change: true, review_weekend_buy_point_change: "BECAME_EXTENDED",
});
const poolOnly = row("POOLONLY", {
  ibd_entry_status: "EXTENDED", review_a_active: true,
  review_membership: "OUT", review_membership_event: "IN → OUT",
  review_a_event: "", review_a_week_event: "ZONE → EXT",
  review_a_has_value_change: true, review_has_value_change: true,
  review_weekend_buy_point_change: "BECAME_EXTENDED",
  review_b_active: true, review_b_entry_valid: true, review_b_status: "ACTIONABLE",
  review_b_display_event: "CURRENT", review_b_has_value_change: false,
});
const near = row("NEAR", {
  signal: false, review_watch_active: false,
  bf_watch_active: true, review_a_active: false, review_b_active: false,
  bf_watch_type: "pivot", bf_watch_trigger_price: 180, ibd_entry_status: null,
});
// This fixture simulates an established Midweek comparison, independent of the
// current published data (which can correctly have no comparison history).
payload.default_period = "MIDWEEK";
payload.meta.midweek_available = true;
payload.meta.midweek_baseline_available = true;
payload.meta.complete_snapshot_date = "2026-10-09";
payload.meta.midweek_snapshot_date = "2026-10-14";
payload.meta.review_comparison_basis = "MIDWEEK";
payload.meta.review_comparison_date = "2026-10-13";
payload.views.midweek.rows = [aOnly, belowOut, bOnly, dual, poolOnly, returned, revertedZone, near];

const server = spawn("python", ["-m", "http.server", String(port), "--directory", root], { stdio: "ignore" });
async function ready() {
  for (let i = 0; i < 80; i++) {
    try {
      const c = net.connect(port, "127.0.0.1");
      await new Promise((resolve, reject) => { c.once("connect", resolve); c.once("error", reject); });
      c.destroy(); return;
    } catch (_) { await new Promise(r => setTimeout(r, 100)); }
  }
  throw new Error("Local static server failed to start");
}
(async () => {
  await ready();
  const executablePath = process.env.CHROMIUM_EXECUTABLE || ["/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"]
    .find(p => fs.existsSync(p));
  const browser = await chromium.launch(executablePath ? { executablePath, headless: true, args: ["--no-sandbox"] } : { channel: "chrome", headless: true });
  try {
    // Exercise the actual production build before intercepting any requests.
    // Check every visible Pool link, including stocks outside the initial viewport.
    {
      const page=await browser.newPage({viewport:{width:390,height:844},isMobile:true,hasTouch:true});
      await page.goto("http://127.0.0.1:8765/");
      await page.waitForSelector("#overview .industry-group-toggle,#overview .no-results",{timeout:15000});
      const watch=JSON.parse(fs.readFileSync(path.join(root,"data/pool_exit_watch.json"),"utf8"));
      const actual=JSON.parse(fs.readFileSync(path.join(root,"data/dashboard.json"),"utf8"));
      const period=actual.default_period==="MIDWEEK"?"midweek":"complete";
      if(watch.available && !(period==="midweek" && watch.midweek_fallback) &&
         watch.dates[period]===actual.meta[period+"_snapshot_date"]){
        const pending=watch[period].filter(r=>r.phase==="AWAITING_DATA" && !r.events?.length);
        const labels=await page.locator("#overview tr[data-code]").evaluateAll(rows=>
          Object.fromEntries(rows.map(r=>[r.dataset.code,r.cells[6].textContent])));
        assert.deepEqual(pending.filter(r=>labels[r.code]!=="No Data").map(r=>r.code),[]);
        console.log("Verified missing Exit observations",pending.length);
      }
      const audit=await page.evaluate(async()=>{
        const home=document.querySelector("#overview");
        const nextPaint=()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>resolve())));
        const summary=()=>[...home.querySelectorAll("[data-industry]")].filter(b=>
          /software.*infrastructure|oil.*midstream/i.test(b.dataset.industry))
          .map(b=>[b.dataset.industry,...[...b.querySelectorAll(".metric")].map(m=>m.textContent)]);
        const result={date:home.querySelector("#overview-date").innerText,industries:summary(),checked:0,errors:[],
          coverage:home.querySelector("#overview-status").innerText,rows:home.querySelectorAll("tr[data-code]").length};
        const visible=el=>el && el.getBoundingClientRect().top>=0 && el.getBoundingClientRect().bottom<=innerHeight;
        for(const group of home.querySelectorAll("[data-industry]")){
          group.click();
          for(const row of group.closest("section").querySelectorAll("tr[data-code]")){
            if(!row.nextElementSibling?.matches(".industry-detail-row"))row.click();
            const link=[...row.nextElementSibling.querySelectorAll("button")].find(b=>b.textContent.startsWith("Pool"));
            if(!link)continue;
            link.click();
            await nextPaint();
            const selected=document.querySelector("#app .review-table tr.selected");
            const industry=document.querySelector("#app .mobile-detail-row .mobile-detail-industry")?.textContent;
            const back=document.querySelector("#inspection-bar button");
            if(selected?.dataset.code!==row.dataset.code || industry!==group.dataset.industry || !visible(back))
              result.errors.push([row.dataset.code,selected?.dataset.code,industry,group.dataset.industry,visible(back)]);
            result.checked++;
            const returned=new Promise((resolve,reject)=>{
              const timeout=setTimeout(()=>reject(Error("Overview return timed out")),5000);
              window.addEventListener("hashchange",()=>{clearTimeout(timeout);resolve();},{once:true});
            });
            back.click();
            await returned;
          }
          group.click();
        }
        return result;
      });
      console.log("Industry snapshot audit",JSON.stringify(audit));
      assert.deepEqual(audit.errors,[]);
      await page.close();
    }
    // A saved Pool view may contain the correct ticker but point to a different
    // price. Follow the real overview link, not a synthetic filter click.
    for (const width of [320,390,768,900,1360]) {
      const page=await browser.newPage({viewport:{width,height:840}});
      const snapshot=structuredClone(payload);
      snapshot.views.midweek.rows=[{...dual,industry:"Old taxonomy",review_membership:"IN",review_data_available:true,
        ibd_entry_status:"UNCONFIRMED",review_b_price:185,review_b_pct:2,
        review_b_close:188.7,review_b_date:"2026-10-14",review_b_rule:"pivot"}];
      await page.route("**/data/dashboard.json",r=>r.fulfill({json:snapshot}));
      await page.route(rsUrl,r=>r.fulfill({json:softwareSnapshot(snapshot.views.midweek.rows,()=>[96,92,91,90],92)}));
      await page.route("**/data/pullback_confirm.json",r=>r.fulfill({status:503}));
      await page.route("**/data/pool_exit_watch.json",r=>r.fulfill({status:503}));
      await page.goto("http://127.0.0.1:8765/");
      await page.locator('#overview [data-industry="Software"]').click({timeout:7000});
      await page.locator('#overview tr[data-code="DUAL"]').click();
      await page.locator('#overview .industry-detail-row button').filter({hasText:"Actionable"}).click();
      const selected=page.locator('.review-table tr.selected[data-code="DUAL"]');
      await selected.waitFor({timeout:7000});
      assert.equal(await selected.locator(".bp-status-line.is-active .status-text").innerText(),"ACTIONABLE");
      assert.match(await page.locator(width<=760?".mobile-detail-row":".selected-strip").innerText(),/185/);
      await page.evaluate(()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done()))));
      const back=page.locator("#inspection-bar button");
      const rect=await back.boundingBox();
      assert.ok(rect && rect.y>=0 && rect.y+rect.height<=840);
      assert.match(await page.locator("#inspection-bar").innerText(),/Software.*DUAL/);
      assert.match(await page.locator(width<=760?".mobile-detail-row":".selected-strip").innerText(),/Software/);
      if(width>=768)assert.ok(await page.locator("#app .status-label").evaluateAll(labels=>labels.length>0 &&
        labels.every(node=>node.scrollWidth<=node.clientWidth+1)));
      await back.click();
      const homeRow=page.locator('#overview tr.selected[data-code="DUAL"]');
      await homeRow.waitFor({timeout:6000});
      assert.equal(await homeRow.getAttribute("aria-expanded"),"true");
      assert.equal(await page.locator('#app [data-action="scope"][data-value="CHANGES"]').getAttribute("aria-pressed",{timeout:4000}),"true");
      assert.equal(await selected.count(),0);
      await page.goForward();
      await selected.waitFor({timeout:6000});
      await page.goBack();
      await homeRow.waitFor({timeout:6000});
      await page.close();
    }
    for (const viewport of [
      { width: 1680, height: 960 }, { width: 1360, height: 900 },
      { width: 1200, height: 900 }, { width: 900, height: 900 }, { width: 800, height: 900 },
      { width: 1024, height: 900 }, { width: 760, height: 844 },
      { width: 430, height: 844 }, { width: 390, height: 844 },
      { width: 350, height: 844 }, { width: 320, height: 844 },
    ]) {
      const page = await browser.newPage({ viewport, deviceScaleFactor: 1 });
      page.on("pageerror", error => { throw error; });
      let poolRequests = 0, watchRequests = 0, rsRequests = 0;
      await page.route("**/data/dashboard.json", route => {
        poolRequests++;
        return route.fulfill({status: 200, contentType: "application/json", body: JSON.stringify(payload)});
      });
      await page.route(rsUrl, route => {
        rsRequests++;
        return route.fulfill({json: softwareSnapshot(payload.views.midweek.rows, () => [96,92,91,90], 92)});
      });
      await page.route("**/data/pool_exit_watch.json", route => {
        watchRequests++;
        return route.fulfill({json: {
          available: true, dates: {complete:"2026-10-09"}, complete:[{
            code:"RETURNED", snapshot_date:"2026-10-09", phase:"RETURNED", current_in_pool:true,
            original_ceiling:100, latest_close:101, events:[]
          }], midweek:[], midweek_fallback:true,
          structure:{status:"EMPTY", rows:[], meta:{}}
        }});
      });
      await page.goto("http://127.0.0.1:8765/#pool", { waitUntil: "domcontentloaded" });
      await page.locator(".review-section").waitFor();
      await page.waitForFunction(() => window.BFIndustryRS.status() === "ready");
      assert.equal(poolRequests, 1, "All Pool consumers must share one request");
      assert.equal(rsRequests, 1);
      assert.equal(watchRequests, 0, "Watch must be lazy");
      assert.equal(await page.locator(".review-table tbody tr[data-code]").count(), 7, "Changes scope excludes Near");
      assert(await page.locator('[data-action="status"][data-value="NEAR_BREAKOUT"]').isDisabled());

      for (const outCode of ["AWEEK", "BELOWOUT"]) {
        const outRow = page.locator(`.review-table tbody tr[data-code="${outCode}"]`);
        assert((await outRow.innerText()).includes("OUT"), "OUT must be visible without expanding");
        const statusCell = outRow.locator('td[data-field="ibd_entry_status"]');
        const statusBox = await statusCell.boundingBox();
        const statusRect = await statusCell.locator(".status-stack .status-text").boundingBox();
        const outRect = await statusCell.locator(".status-stack .pool-out-indicator").boundingBox();
        assert(statusBox && statusRect && outRect, "Status and OUT must be visible");
        assert(outRect.y >= statusRect.y + statusRect.height - 1,
          `${outCode} OUT must appear on the second line (${viewport.width}px)`);
        assert(Math.abs((outRect.x + outRect.width / 2) - (statusRect.x + statusRect.width / 2)) <= 2,
          `${outCode} OUT must be centered below status (${viewport.width}px)`);
        assert(statusRect.x >= statusBox.x - 1 &&
          statusRect.x + statusRect.width <= statusBox.x + statusBox.width + 1,
          `${outCode} status must not be horizontally clipped (${viewport.width}px)`);
        assert(outRect.y + outRect.height <= statusBox.y + statusBox.height + 1,
          `${outCode} OUT must fit inside the existing row height (${viewport.width}px)`);
      }
      const reverted = page.locator('.review-table tbody tr[data-code="REVERTZONE"]');
      assert((await reverted.locator('td[data-field="review_change_label"]').innerText()).includes("BELOW → ZONE"),
        "A daily re-entry is visible in Review Now even after returning to the Weekend zone");
      const returnedRow = page.locator('.review-table tbody tr[data-code="RETURNED"]');
      assert((await returnedRow.locator('td[data-field="review_change_label"]').innerText()).includes("TO WEEKEND"),
        "A return from B to the immutable Weekend price is a visible one-day event");
      if (viewport.width <= 760) {
        assert.equal((await returnedRow.locator(".mobile-change-hint").innerText()).trim(), "To Weekend");
      }
      const poolRow = page.locator('.review-table tbody tr[data-code="POOLONLY"]');
      const poolChange = poolRow.locator('td[data-field="review_change_label"]');
      assert((await poolChange.innerText()).includes("POOL OUT"),
        "Review Now reveals membership-only event, not older Weekend history");
      assert(!(await poolChange.innerText()).includes("ZONE → EXT"));
      if (viewport.width <= 760) {
        assert.equal((await poolRow.locator(".mobile-change-hint").innerText()).trim(), "Pool OUT",
          "Mobile Ticker hints and expanded Change must share event provenance");
        await poolRow.click();
        const poolDetail = page.locator(".mobile-detail-row .mobile-event-breakdown");
        assert((await poolDetail.innerText()).includes("POOL OUT"));
      }
      await page.locator('[data-action="status"][data-value="ACTIONABLE"]').click();
      assert.equal(await page.locator('.review-table tbody tr[data-code="POOLONLY"]').count(), 0,
        "Unchanged Midweek ACTIONABLE cannot pull changed Weekend EXTENDED into Review Now");
      await page.locator('[data-action="status"][data-value="ACTIONABLE"]').click();
      const dualRow = page.locator('.review-table tbody tr[data-code="DUAL"]');
      if (viewport.width > 760) {
        const changeCell = dualRow.locator('td[data-field="review_change_label"]');
        const changeBounds = await changeCell.boundingBox();
        const dualLines = changeCell.locator(".change-line");
        assert.equal(await dualLines.count(), 2, "Two sources produce exactly two rows");
        assert(changeBounds, "Dual-event Change cell exists");
        for (let i = 0; i < 2; i++) {
          const line = await dualLines.nth(i).boundingBox();
          assert(line && line.y >= changeBounds.y - 1 &&
            line.y + line.height <= changeBounds.y + changeBounds.height + 1,
            "Dual Change line must stay within its compact row");
          assert(line.x + line.width <= changeBounds.x + changeBounds.width + 1,
            "Dual Change line must not spill into Stage or neighboring cells");
        }
        const rowBounds = await dualRow.boundingBox();
        assert(rowBounds && rowBounds.height <= 72,
          `Dual-event + OUT may grow only enough to show all three facts (${rowBounds?.height}px)`);
        const status = dualRow.locator('td[data-field="ibd_entry_status"]');
        const statusBounds = await status.boundingBox();
        const out = await status.locator(".pool-out-indicator").boundingBox();
        assert(statusBounds && out && out.y + out.height <= statusBounds.y + statusBounds.height + 1,
          "Dual-BP + OUT stack must fit the compact status cell");
      } else {
        const active = dualRow.locator(".bp-status-line.is-active .status-text");
        assert.equal(await active.count(), 1, "Mobile dual-BP row marks one active status");
        assert(await active.isVisible(), "Mobile dual-BP status is visible");
      }
      if (viewport.width > 760) {
        const empty = page.locator(".selected-strip.empty");
        const emptyBox = await empty.boundingBox();
        assert(emptyBox && emptyBox.height <= 44,
          `Empty Selected Overview must be compact (${emptyBox?.height}px)`);
      }
      const bRow = page.locator('.review-table tbody tr[data-code="BONLY"]');
      if (viewport.width > 760) {
        const mainChange = bRow.locator('td[data-field="review_change_label"]');
        assert((await mainChange.locator(".change-origin").innerText()) === "Midweek");
        assert((await mainChange.locator(".change-event").innerText()) === "NEW");
        assert(await mainChange.locator(".change-basis").isHidden(),
          "Historical comparison belongs to hover or details, not the table");
        const rect = await bRow.boundingBox();
        assert(rect && rect.height <= 48, `Single-event row must stay compact at ${viewport.width}px (was ${rect?.height}px)`);
      }
      assert((await bRow.innerText()).includes("UNCONFIRMED"), "B-only event uses B status");
      assert((await bRow.innerText()).includes("-2.70%"), "B-only event uses B reference");
      await bRow.click();
      if (viewport.width <= 760) {
        const detail = page.locator(".mobile-inline-review");
        await detail.waitFor();
        const mobileText = await detail.innerText();
        assert(mobileText.toUpperCase().includes("MIDWEEK BUY POINT"), "Mobile B label");
        assert(!mobileText.includes("4W"), "B pullback must not borrow A history");
        assert(mobileText.includes("Dry 3/3"));
        assert((await detail.innerText()).includes("11W"), "Mobile B base, not A");
      } else {
        const selected = page.locator(".selected-strip");
        assert((await selected.innerText()).includes("Midweek Buy Point 185"), "Desktop B label");
        assert((await selected.innerText()).includes("11W"), "Desktop B base, not A");
        assert((await selected.innerText()).includes("Dry 3/3"));
      }

      await page.locator('[data-action="scope"][data-value="ALL_SIGNALS"]').click();
      assert.equal(await page.locator(".review-table tbody tr[data-code]").count(), 8, "All Review includes Near");
      // Scope changes retain selection; clicking the same mobile row again
      // would intentionally toggle the selection off.
      const selected = await page.locator(".selected-strip").innerText();
      assert(selected.includes("Weekend Buy Point 170"), "All Review restores A primary");
      assert(selected.includes("Dry 1/3"), "All Review restores the Weekend score");

      const overflow = await page.evaluate(() => {
        const shell = document.querySelector(".results-section .table-shell");
        const table = shell?.querySelector(".review-table");
        const fields = Array.from(table?.querySelectorAll("thead th[data-field]") || [])
          .filter(th => getComputedStyle(th).display !== "none").map(th => th.dataset.field);
        return {
          body: document.documentElement.scrollWidth > window.innerWidth + 2,
          table: shell && shell.scrollWidth > shell.clientWidth + 2,
          fields,
        };
      });
      assert(!overflow.body, "No body-level horizontal overflow at " + viewport.width);
      assert(!overflow.table, "Stock table must fit without horizontal scrolling at " + viewport.width);
      if (viewport.width > 760) {
        const expected = viewport.width >= 1200 ? 11 : viewport.width >= 900 ? 9 : 6;
        assert.equal(overflow.fields.length, expected,
          "Allocate desktop table width before hiding secondary columns at " + viewport.width);
        assert(overflow.fields.includes("code") && overflow.fields.includes("ibd_entry_status") &&
          overflow.fields.includes("current_vs_ibd_candidate_pct") && overflow.fields.includes("rs_percentile"),
          "Keep primary decision columns visible on every desktop");
      }
      if (viewport.width === 1680) await assertDesktopListHeight(page,"#app [data-table-shell]");
      await page.evaluate(() => {
        window.BFIndustryRS = {
          status: () => "ready", industryForCode: () => "Software",
          industryRS: () => 92, stockRS: code => ({ BONLY: 99, AWEEK: 96, BELOWOUT: 93, NEAR: 90 })[code],
        };
      });
      await page.locator('#app [data-action="toggle-view"]').click();
      const toggle = page.locator("#app .industry-group-toggle").first();
      await toggle.waitFor();
      const alignment = async () => toggle.evaluate(button => {
        const bounds = selector => button.querySelector(selector).getBoundingClientRect();
        const arrow = bounds(".industry-chevron");
        const name = bounds(".industry-name");
        return {
          centerDelta: Math.abs((arrow.top + arrow.height / 2) - (name.top + name.height / 2)),
          arrowOffset: arrow.top - button.getBoundingClientRect().top,
        };
      });
      const closedAlignment = await alignment();
      assert(closedAlignment.centerDelta <= 1.5,
        `Collapsed Industry arrow/name must share a center line at ${viewport.width}px (delta=${closedAlignment.centerDelta})`);
      assert.equal(await toggle.locator(".industry-top3").count(),0);
      await toggle.click();
      assert.equal(await toggle.getAttribute("aria-expanded"), "true");
      const openAlignment = await alignment();
      assert(openAlignment.centerDelta <= 1.5,
        `Expanded Industry arrow/name must share a center line at ${viewport.width}px (delta=${openAlignment.centerDelta})`);
      assert(Math.abs(openAlignment.arrowOffset - closedAlignment.arrowOffset) <= 1,
        `Industry title must not jump when expanding at ${viewport.width}px`);
      assert.match(await toggle.getAttribute("title"),/Actionable · \d+ Changed/);
      assert.equal(await page.locator("#app .sector-head button").count(),6);
      assert(await page.locator('#app .industry-stock-table tbody tr[data-code]').count() >= 2);
      // At <=760px all inactive BP status lines are CSS-hidden. The Industry
      // row must tag exactly one active source, otherwise dual-BP status
      // becomes entirely invisible while the rest of the row is present.
      const dualIndustry = page.locator('#app .industry-stock-table tbody tr[data-code="BONLY"]');
      const dualStatus = dualIndustry.locator(".bp-status-line.is-active .status-text");
      assert.equal(await dualStatus.count(), 1, "Industry dual-BP row must designate one visible status");
      assert(await dualStatus.isVisible(), `Industry dual-BP status is visible at ${viewport.width}px`);
      for (const outCode of ["AWEEK", "BELOWOUT"]) {
        const industryOut = page.locator(`#app .industry-stock-table tbody tr[data-code="${outCode}"]`);
        const cell = industryOut.locator("td:nth-child(3)");
        const cellRect = await cell.boundingBox();
        const labelRect = await cell.locator(".status-stack .status-text").boundingBox();
        const outRect = await cell.locator(".status-stack .pool-out-indicator").boundingBox();
        assert(cellRect && labelRect && outRect, "Industry status and OUT must be visible");
        assert(outRect.y >= labelRect.y + labelRect.height - 1,
          `${outCode} Industry OUT must appear below the status (${viewport.width}px)`);
        assert(labelRect.x >= cellRect.x - 1 &&
          labelRect.x + labelRect.width <= cellRect.x + cellRect.width + 1,
          `${outCode} Industry status must not clip (${viewport.width}px)`);
        assert(outRect.y + outRect.height <= cellRect.y + cellRect.height + 1,
          `${outCode} Industry OUT must fit within row height (${viewport.width}px)`);
      }
      const after = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 2);
      assert(!after, "Industry view overflow at " + viewport.width);
      if (viewport.width === 1680) await assertDesktopListHeight(page,"#app [data-industry-list]");

      // Re-sort groups so a CLOSED higher-RS industry precedes the expanded
      // group. Arrow navigation must skip its DOM-mounted hidden stock rows.
      await page.evaluate(() => {
        window.BFIndustryRS.industryForCode = code => code === "NEAR" ? "Energy" : "Software";
        window.BFIndustryRS.industryRS = industry => industry === "Energy" ? 99 : 92;
        document.getElementById("app").dispatchEvent(new Event("bf-rs-updated"));
      });
      // The earlier view can have expanded a stale/unclassified group
      // before the synthetic RS source was installed. Expand the actual
      // newly resolved Software group after the reference refresh.
      const softwareToggle = page.locator('#app .industry-group-toggle[data-industry="Software"]');
      assert.equal(await softwareToggle.count(), 1, "Refreshed Industry groups have their real labels");
      if ((await softwareToggle.getAttribute("aria-expanded")) !== "true") await softwareToggle.click();
      const industryShell = page.locator("#app [data-industry-list]");
      assert(await industryShell.locator('.industry-group-body:not([hidden]) tbody tr[data-code]').count() > 0,
        "Keyboard test requires visible stock rows in the expanded group");
      assert(await industryShell.locator('.industry-group-body[hidden] tbody tr[data-code]').count() > 0,
        "Keyboard test requires an additional collapsed industry group");
      await industryShell.focus();
      await page.keyboard.press("ArrowUp");
      const lastVisible = page.locator("#app .industry-stock-table tbody tr.selected");
      assert.equal(await lastVisible.count(), 1, "ArrowUp selects one visible industry ticker");
      assert(await lastVisible.isVisible(), "Keyboard may not select a collapsed group row");
      const originalCode = await lastVisible.getAttribute("data-code");
      await page.keyboard.press("ArrowDown");
      assert.equal(await page.locator("#app .industry-stock-table tbody tr.selected").getAttribute("data-code"), originalCode,
        "ArrowDown at the last visible ticker cannot deselect the row");
      await page.locator('[data-action="quick"][data-field="change"][data-value="ENTERED_BUY_ZONE"]').click();
      assert((await page.locator("#app .industry-group-toggle").first().getAttribute("title")).includes("1 Vs Weekend"),
        "What Changed industry concentration must match the cumulative Weekend quick group");
      const quickA = page.locator('#app .industry-stock-table tbody tr[data-code="AWEEK"] td').first();
      assert((await quickA.count()) === 1);
      assert.equal(await page.locator('#app .industry-stock-table tbody tr[data-code="REVERTZONE"]').count(), 0,
        "A latest re-entry matching the fixed Weekend zone must not leak into cumulative What Changed");
      assert(!(await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 2)),
        "Weekend quick group cannot cause Industry overflow");
      // Verify unified navigation over the existing, already-filtered Industry view.
      const currentGroup = await page.locator("#app .industry-group-toggle").first().getAttribute("data-industry");
      const beforeView = await page.locator(".results-section").getAttribute("data-view");
      const beforeRows = await page.locator("#app .industry-stock-table tbody tr[data-code]").count();
      const beforeLayout = await page.locator("#app").boundingBox();
      const clickDock = async key => {
        if (viewport.width > 760) await page.locator(".dock-handle").hover();
        await page.locator("#view-" + key).click();
      };
      if(viewport.width > 760) {
        await page.mouse.move(viewport.width - 10, 10);
        await page.waitForFunction(() => !document.querySelector(".dashboard-dock").classList.contains("is-open"));
        await page.locator(".dock-handle").hover();
        await page.waitForFunction(() => document.querySelector(".dashboard-dock").classList.contains("is-open"));
        const openLayout = await page.locator("#app").boundingBox();
        assert.equal(openLayout.x, beforeLayout.x, "Desktop Dock must not shift content");
        assert.equal(openLayout.width, beforeLayout.width, "Desktop Dock must not narrow content");
        await page.mouse.move(viewport.width - 10, 10);
        await page.waitForFunction(() => !document.querySelector(".dashboard-dock").classList.contains("is-open"));
      }
      await page.evaluate(() => {window.__dockTestSession = true;});
      await clickDock("exit");
      await page.locator('#rows tr[data-code="RETURNED"]').click();
      await page.locator('#exit-view a[data-dashboard-link="pool"]:visible').click();
      assert.equal(await page.locator(".results-section").getAttribute("data-view"), beforeView);
      assert.equal(await page.locator("#app .industry-stock-table tbody tr[data-code]").count(), beforeRows);
      assert.equal(await page.locator("#app .industry-group-toggle").first().getAttribute("data-industry"), currentGroup);
      assert.equal(await page.evaluate(() => window.__dockTestSession), true, "Internal link must not reload");
      await clickDock("structure");
      await clickDock("pool");
      assert.equal(poolRequests, 1);
      assert.equal(watchRequests, 1);
      assert.equal(rsRequests, 1, "Dock switching must not refresh RS");
      assert.equal(await page.locator("#view-pool").getAttribute("aria-pressed"), "true");
      assert.equal(await page.locator("#exit-view").isVisible(), false);
      assert.equal(await page.locator("#structure-view").isVisible(), false);
      assert((await page.locator(".dashboard-snapshot").innerText()).includes("4 Tracked OUT"),
        "Midweek still reports tracked OUT rows");
      await page.locator('[data-action="period"][data-value="WEEKEND"]').click();
      assert(!(await page.locator(".dashboard-snapshot").innerText()).includes("Tracked OUT"),
        "Weekend must not show a misleading zero for the Midweek-only statistic");
      await page.close();
    }

    // Recover transport/invalid-payload failures without discarding another
    // view's state. Touch landscape keeps the same persistent bottom Dock.
    {
      const page = await browser.newPage({viewport:{width:390,height:844}, hasTouch:true, isMobile:true});
      const errors = [];
      page.on("pageerror", error => errors.push(String(error)));
      let poolRequests=0, watchRequests=0, rsRequests=0;
      await page.route("**/data/dashboard.json", route => {
        poolRequests++;
        if(poolRequests===1) return route.fulfill({status:503,body:"Unavailable"});
        if(poolRequests===2) return route.fulfill({json:{}});
        if(poolRequests===3) return route.fulfill({json:{...payload,default_period:"WEEKEND",
          views:{...payload.views,weekend:{...payload.views.weekend,rows:[null]}}}});
        // Passes shallow/row shape checks but fails the first real render.
        if(poolRequests===4) return route.fulfill({json:{...payload,
          meta:{...payload.meta,warnings:"invalid warnings"}}});
        return route.fulfill({json:payload});
      });
      await page.route("**/data/pool_exit_watch.json", route => {
        watchRequests++;
        if(watchRequests===1) return route.fulfill({status:200,body:"invalid JSON"});
        return route.fulfill({json:{
          available:true, dates:{complete:"2026-10-09",midweek:"2026-10-14"}, complete:[{
            code:"RECOVERED",snapshot_date:"2026-10-09",phase:"RETURNED",
            current_in_pool:true,original_ceiling:100,latest_close:101,events:[]
          }], midweek:[{code:"MID",snapshot_date:"2026-10-14",phase:"PROVISIONAL_OUT",events:[]}],
          midweek_fallback:false, structure:{status:"EMPTY",rows:[]}
        }});
      });
      await page.route(rsUrl, route => {
        rsRequests++;
        return route.fulfill({json: softwareSnapshot(
          payload.views.midweek.rows.filter(r=>r.code!=="BELOWOUT"),
          code => code==="AWEEK" ? [91,90,89,88] : code==="BONLY" ? [98,97,96,95] : [95,90,85,80], 95, payload.views.midweek.rows
        )});
      });
      const clickDock = key => page.locator("#view-"+key).click();
      const assertDock = async () => {
        const dims = await page.evaluate(() => {
          const dock = document.querySelector(".dock-items");
          const box = dock.getBoundingClientRect();
          return {visible:getComputedStyle(dock).visibility==="visible", inert:dock.inert,
            height:box.height, bottom:innerHeight-box.bottom,
            handle:getComputedStyle(document.querySelector(".dock-handle")).display,
            scrollWidth:document.documentElement.scrollWidth,width:innerWidth,
            padding:parseFloat(getComputedStyle(document.querySelector("[data-dashboard-view]:not([hidden])")).paddingBottom)};
        });
        assert(dims.visible && !dims.inert && dims.handle==="none", JSON.stringify(dims));
        assert(dims.height<=53 && dims.bottom>=0 && dims.bottom<=20, JSON.stringify(dims));
        assert(dims.padding>=dims.height+dims.bottom && dims.scrollWidth<=dims.width+1, JSON.stringify(dims));
      };
      await page.goto("http://127.0.0.1:8765/#pool");
      await page.locator(".error-card").waitFor();
      assert.equal(rsRequests,0,"No RS request on failed Pool prerequisite");
      await assertDock();
      await clickDock("exit");
      await page.waitForFunction(()=>document.querySelector("#asof").textContent.includes("unavailable"));
      assert.equal(watchRequests,1);
      await Promise.all([page.waitForResponse(r=>r.url().endsWith("/pool_exit_watch.json")),clickDock("structure")]);
      await page.waitForFunction(()=>document.querySelector("#structure-asof").textContent.includes("EMPTY"));
      await page.waitForFunction(()=>window.BFIndustryRS.status()==="ready");
      assert.equal(rsRequests,1,"Successful secondary view may initialize shared RS without Pool");
      assert.equal(await page.locator('#rows tr[data-code="RECOVERED"]').count(),1);
      await clickDock("pool");
      await page.waitForFunction(()=>document.querySelector(".error-card")?.textContent.includes("incomplete"));
      assert.equal(rsRequests,1);
      await clickDock("exit");
      assert.equal(await page.locator('#period option[value="midweek"]').evaluate(option=>option.disabled),false);
      await page.locator("#period").selectOption("midweek");
      assert.equal(await page.locator("#asof").textContent(),"2026-10-14 · MIDWEEK");
      assert.equal(await page.locator('#rows tr[data-code="MID"]').count(),1);
      assert.equal(await page.locator('#rows tr[data-code="RECOVERED"]').count(),0);
      await page.setViewportSize({width:844,height:390});
      await assertDock();
      await clickDock("structure");
      await Promise.all([page.waitForResponse(r=>r.url().endsWith("/data/dashboard.json")),clickDock("pool")]);
      await page.waitForFunction(()=>document.querySelector(".error-card")?.textContent.includes("incomplete"));
      assert.equal(poolRequests,3,"Null rows must fail closed");
      assert.equal(rsRequests,1);
      await clickDock("exit");
      await clickDock("pool");
      await page.waitForFunction(()=>document.querySelector(".error-card")?.textContent.includes("map"));
      assert.equal(poolRequests,4,"An otherwise parseable payload can fail first render");
      assert.equal(rsRequests,1,"Pool render failure must not restart the shared RS source");
      await clickDock("structure");
      await clickDock("pool");
      await page.locator(".review-section").waitFor();
      await page.waitForFunction(()=>window.BFIndustryRS.status()==="ready");
      assert.equal(poolRequests,5,"Pool HTTP, malformed payload and render failures must be retryable and deduplicated");
      assert.equal(rsRequests,1,"Pool recovery reuses the shared RS source");
      await assertDock();
      await clickDock("exit");
      assert.equal(await page.locator("#period").inputValue(),"midweek");
      await clickDock("structure");
      await clickDock("pool");
      assert.equal(poolRequests,5);
      assert.equal(watchRequests,2,"Successful Watch recovery is reused by both views");
      assert.equal(rsRequests,1);

      // Stock: select in landscape, rotate with Pool hidden, return to the
      // identical row and newly generated mobile details (and vice versa).
      const stock = page.locator(".review-table tbody tr[data-code]").first();
      const stockCode = await stock.getAttribute("data-code");
      await stock.click();
      assert.equal(await stock.getAttribute("aria-expanded"),"false");
      assert.equal(await page.locator(".selected-strip").isVisible(),true);
      await clickDock("exit");
      await page.setViewportSize({width:390,height:844});
      await assertDock();
      await clickDock("pool");
      assert.equal(await page.locator(".review-table tr.selected").getAttribute("data-code"),stockCode);
      assert.equal(await page.locator(".review-table tr.selected").getAttribute("aria-expanded"),"true");
      assert.equal(await page.locator(".mobile-detail-row").isVisible(),true);
      await clickDock("structure");
      await page.setViewportSize({width:844,height:390});
      await clickDock("pool");
      assert.equal(await page.locator(".review-table tr.selected").getAttribute("data-code"),stockCode);
      assert.equal(await page.locator(".mobile-detail-row").count(),0);
      assert.equal(await page.locator(".selected-strip").isVisible(),true);

      // Industry independently follows the same breakpoint/visibility lifecycle.
      await page.locator('#app [data-action="toggle-view"]').click();
      await page.locator("#app .industry-group-toggle").first().click();
      const industry = page.locator("#app .industry-stock-table tbody tr[data-code]:visible").first();
      const industryCode = await industry.getAttribute("data-code");
      await industry.click();
      await clickDock("structure");
      await page.setViewportSize({width:390,height:844});
      await clickDock("pool");
      assert.equal(await page.locator("#app .industry-stock-table tr.selected").getAttribute("data-code"),industryCode);
      assert.equal(await page.locator("#app .industry-detail-row").isVisible(),true);
      assert.equal(await page.locator("#app .industry-group-toggle").first().getAttribute("aria-expanded"),"true");
      // Resize while Pool is visible as well; do not fetch or recreate a view.
      await page.setViewportSize({width:844,height:390});
      await page.waitForFunction(()=>!document.querySelector("#app .industry-detail-row"));
      assert.equal(await page.locator("#app .industry-stock-table tr.selected").getAttribute("data-code"),industryCode);
      assert.equal(await page.locator(".selected-strip").isVisible(),true);

      // Both retained mobile detail rows must resolve their own ticker, even
      // when the other pane is hidden, not the shared overview's selection.
      await page.setViewportSize({width:390,height:844});
      await page.locator('#app [data-action="toggle-view"]').click();
      const selectCode = async (selector, code) => {
        const row = page.locator(selector + ' tr[data-code="' + code + '"]');
        if (!(await row.getAttribute("class") || "").split(" ").includes("selected")) await row.click();
      };
      const stockRef = ".mobile-detail-row [data-mobile-rs-reference]";
      const industryRef = "#app .industry-detail-row [data-mobile-rs-reference]";
      const overviewRef = ".selected-strip .selected-rs .selected-value";
      const assertRS = async (selector, expected) => {
        await page.waitForFunction(({selector,expected}) =>
          document.querySelector(selector)?.textContent.trim() === expected, {selector,expected});
      };
      const aRS = "91 1M 90 · 3M 89 · 6M 88";
      const bRS = "98 1M 97 · 3M 96 · 6M 95";
      await selectCode(".review-table", "AWEEK");
      await assertRS(stockRef, aRS);
      await page.locator('#app [data-action="toggle-view"]').click();
      await selectCode("#app .industry-stock-table", "BONLY");
      await assertRS(industryRef, bRS);
      await assertRS(stockRef, aRS);
      await assertRS(overviewRef, bRS);
      await page.locator('#app [data-action="toggle-view"]').click();
      await assertRS(stockRef, aRS);
      await assertRS(industryRef, bRS);
      await assertRS(overviewRef, aRS);
      await clickDock("exit");
      await clickDock("pool");
      await assertRS(stockRef, aRS);
      await page.locator('#app [data-action="toggle-view"]').click();
      await assertRS(industryRef, bRS);
      // Missing RS must not inherit the other pane's rating.
      await selectCode("#app .industry-stock-table", "BELOWOUT");
      await assertRS(industryRef, "N/A");
      await assertRS(stockRef, aRS);
      await assertRS(overviewRef, "N/A");
      await page.locator('#app .industry-stock-table tr[data-code="BELOWOUT"]').click();
      assert.equal(await page.locator("#app .industry-detail-row").count(),0);
      await assertRS(stockRef, aRS);
      assert.equal(poolRequests,5);
      assert.equal(watchRequests,2);
      assert.equal(rsRequests,1);
      assert.deepEqual(errors,[]);
      await page.close();

      // A valid unavailable snapshot is a successful fetch, not a network error.
      const unavailable = await browser.newPage({viewport:{width:844,height:390},hasTouch:true,isMobile:true});
      let unavailableRequests=0;
      await unavailable.route(rsUrl, route => route.fulfill({status:503}));
      await unavailable.route("**/data/pool_exit_watch.json", route => {
        unavailableRequests++;
        return route.fulfill({json:{available:false,dates:{},complete:[],midweek:[],
          structure:{status:"MISSING",rows:[]}}});
      });
      await unavailable.goto("http://127.0.0.1:8765/#structure");
      await unavailable.waitForFunction(()=>document.querySelector("#structure-asof").textContent.includes("MISSING"));
      await unavailable.locator("#view-exit").click();
      await unavailable.locator("#view-structure").click();
      assert.equal(unavailableRequests,1);
      await unavailable.close();
    }

    // Mobile: a slow RS request may finish while Pool is hidden. Long lists
    // must restore selection and scroll, with their last expanded detail
    // scrollable above the floating dock.
    const page = await browser.newPage({viewport:{width:390,height:844}, hasTouch:true, isMobile:true});
    page.on("pageerror", error => { throw error; });
    const longPayload = structuredClone(payload);
    longPayload.views.midweek.rows = Array.from({length:60}, (_,i)=>({
      ...aOnly, code:"TEST" + String(i).padStart(2,"0")
    }));
    let releaseRS;
    const rsGate = new Promise(resolve => { releaseRS=resolve; });
    let poolRequests=0, rsRequests=0;
    await page.route("**/data/dashboard.json", route=>{
      poolRequests++; return route.fulfill({json:longPayload});
    });
    await page.route("**/data/pool_exit_watch.json", route=>route.fulfill({
      json:{available:true,dates:{},complete:[],midweek:[],structure:{status:"EMPTY",rows:[]}}
    }));
    await page.route(rsUrl, async route => {
      rsRequests++; await rsGate;
      return route.fulfill({json: softwareSnapshot(longPayload.views.midweek.rows, () => [95,90,85,80], 95)});
    });
    await page.goto("http://127.0.0.1:8765/#pool");
    await page.locator(".review-section").waitFor();
    const scrollToEnd = async selector => {
      await page.locator(selector).evaluate(el=>{el.scrollTop=el.scrollHeight;});
      await page.evaluate(()=>window.scrollTo(0,document.documentElement.scrollHeight));
    };
    const assertDetailClear = async selector => {
      const box=await page.locator(selector).boundingBox();
      const dock=await page.locator(".dock-items").boundingBox();
      assert(box && dock && box.y+box.height <= dock.y+2, selector+" must clear Dock");
    };
    await scrollToEnd("[data-table-shell]");
    const lastStock=page.locator(".review-table tbody tr[data-code]").last();
    const lastCode=await lastStock.getAttribute("data-code");
    await lastStock.click();
    await scrollToEnd("[data-table-shell]");
    await assertDetailClear(".mobile-detail-row");
    const savedScroll=await page.locator("[data-table-shell]").evaluate(el=>el.scrollTop);
    const savedOuter=await page.evaluate(()=>scrollY);
    assert(savedScroll>0);
    await page.locator("#view-exit").click();
    releaseRS();
    await page.waitForFunction(()=>window.BFIndustryRS.status()==="ready");
    await page.locator("#view-pool").click();
    assert.equal(await page.locator(".review-table tbody tr[aria-expanded=true]").getAttribute("data-code"),lastCode);
    assert.equal(await page.locator("[data-table-shell]").evaluate(el=>el.scrollTop),savedScroll);
    assert.equal(await page.evaluate(()=>scrollY),savedOuter);
    assert.equal(poolRequests,1);
    assert.equal(rsRequests,1);
    await scrollToEnd("[data-table-shell]");
    await assertDetailClear(".mobile-detail-row");
    await page.locator('#app [data-action="toggle-view"]').click();
    await page.locator("#app .industry-group-toggle").first().click();
    await scrollToEnd("#app [data-industry-list]");
    await page.locator("#app .industry-stock-table tbody tr[data-code]").last().click();
    await scrollToEnd("#app [data-industry-list]");
    await assertDetailClear("#app .industry-detail-row");
    await page.locator("#view-structure").click();
    await page.locator("#view-pool").click();
    assert.equal(await page.locator("#app .industry-group-toggle").first().getAttribute("aria-expanded"),"true");
    assert.equal(await page.locator("#app .industry-detail-row").count(),1);
    await page.close();
  } finally { await browser.close(); }
  console.log("1680/1360/1024 desktop + 320/350/390/430/760px browser status-layout smoke passed");
})().catch(error => { console.error(error); process.exitCode = 1; }).finally(() => server.kill());
