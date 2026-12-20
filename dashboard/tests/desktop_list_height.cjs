"use strict";
const assert = require("node:assert/strict");

// Exercise the real scroll container with enough content to exceed any
// viewport, without altering fixture tickers or their order/selection.
async function assertDesktopListHeight(page, selector) {
  const originalViewport = page.viewportSize();
  const list = page.locator(selector);
  const scroll = await list.evaluate(el => ({top:el.scrollTop, outer:scrollY}));
  await list.evaluate(el => {
    const filler = document.createElement("div");
    filler.dataset.heightProbe = "";
    filler.style.cssText = "height:2000px;flex:none";
    el.append(filler);
  });
  try {
    for (const height of [1100, 720, 460]) {
      await page.setViewportSize({width:originalViewport.width,height});
      await page.waitForFunction(selector => {
        const el = document.querySelector(selector);
        const panel = el.closest("[data-dashboard-view]");
        const top = el.getBoundingClientRect().top + scrollY;
        const available = document.documentElement.clientHeight - top
          - parseFloat(getComputedStyle(panel).paddingBottom)
          - (panel.querySelector(".footer-note")?.getBoundingClientRect().height || 0);
        const minimum = Math.min(240,innerHeight*.4);
        // Long lists fill the remaining space; very short screens retain a
        // usable nested list even if the user must scroll the outer page.
        return Math.abs(el.getBoundingClientRect().height - Math.max(minimum,available)) <= 2;
      }, selector);
      const dims = await list.evaluate(el => {
        el.scrollTop = el.scrollHeight;
        return {height:el.clientHeight, scroll:el.scrollHeight,
          end:el.scrollHeight-el.clientHeight-el.scrollTop};
      });
      assert(dims.scroll > dims.height && dims.end <= 2,
        selector+" must retain reachable overflow at "+height+"px");
    }
  } finally {
    await list.evaluate(el => el.querySelector("[data-height-probe]")?.remove());
    await page.setViewportSize(originalViewport);
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    await list.evaluate((el,scroll) => {el.scrollTop=scroll.top;window.scrollTo(0,scroll.outer);},scroll);
  }
}
module.exports = {assertDesktopListHeight};
