"""Industry RS dual-view contracts with executable parsing and ordering fixtures."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest


DASH = Path(__file__).resolve().parents[1]
APP = (DASH / "app.js").read_text(encoding="utf-8")
VIEWS = (DASH / "review_views.js").read_text(encoding="utf-8")
WATCH = (DASH / "watch_runtime.js").read_text(encoding="utf-8")
PULLBACK = (DASH / "pullback_runtime.js").read_text(encoding="utf-8")
RS = (DASH / "rs_runtime.js").read_text(encoding="utf-8")
CSS = (DASH / "styles.css").read_text(encoding="utf-8")
TABLE = (DASH / "table_enhancements.js").read_text(encoding="utf-8")


def test_reference_uses_own_rs_same_commit_without_changing_pool() -> None:
    assert "githhhh/rs-log" in RS
    assert "output/rs_stocks.csv" in RS
    assert "output/rs_industries.csv" in RS
    assert "INDUSTRY_CSV_URL(sha)" in RS
    assert "CSV_URL(sha)" in RS
    assert "META_URL(sha)" in RS
    assert "path=output/rs_meta.json" in RS
    assert "sourceDate = meta.market_session" in RS
    assert "parseIndustries(await industryResponse.text())" in RS
    assert 'app.dispatchEvent(new CustomEvent("bf-rs-updated"))' in RS
    assert "status: \"error\"" in RS
    assert "industry: index.Industry" in RS
    assert '["industry_rs", "IND RS"]' in APP
    assert 'if (field === "industry_rs")' in APP
    # No new authoritative data fields / publications in this feature.
    assert "window.BFIndustryRS" in RS


def test_mobile_views_share_filtering_but_isolate_sort_and_copy() -> None:
    assert 'view: "STOCK"' in APP
    assert "tableHtml(rows).replace(" in APP
    assert "industryHtml(rows).replace(" in APP
    assert "switchReviewView(currentRows)" in APP
    assert "toggleIndustryCard(button,expanded)" in VIEWS
    assert 'app.addEventListener("bf-rs-updated", refreshIndustryReference);' in APP
    assert "industryStockRows(currentRows).map((row) => row.code)" in APP
    assert "industrySelected: { WEEKEND: null, MIDWEEK: null }" in APP
    assert "expandedIndustries: new Set()" in APP
    assert "state.viewScroll[state.view]" in VIEWS
    assert 'data-action="toggle-industry"' in VIEWS
    assert 'data-action="toggle-view"' in VIEWS
    assert 'class="industry-stock-table"' in VIEWS
    assert 'grid-template-columns: 16% 28% 10% 26% 20%;' in CSS
    assert "IND RS" not in TABLE  # No header sorter for industry RS.
    assert 'app.querySelectorAll("[data-table-shell]").forEach(decorateTable)' in TABLE
    assert '[data-industry-list]' in APP
    for runtime in (APP, WATCH, PULLBACK):
        assert "window.BFReviewViews" in runtime
        assert "views.groupRows(" in runtime
        assert "views.industryHtml(" in runtime


NODE_TEST = r"""
const fs = require("node:fs");
const source = fs.readFileSync(process.argv[1], "utf8");
const mode = process.argv[2];
function part(start, end) {
  const first = source.indexOf(start);
  const last = source.indexOf(end, first + start.length);
  if (first < 0 || last < 0) throw Error("missing source section " + start);
  return source.slice(first, last);
}
function eq(actual, expected) {
  if (JSON.stringify(actual) !== JSON.stringify(expected)) {
    throw Error(JSON.stringify(actual) + " != " + JSON.stringify(expected));
  }
}
if (mode === "parse") {
  const helpers = part("  function parseCsvLine(", "  function parseRatings(")
    + part("  function industryKey(", "  function industryForCode(");
  const parse = new Function("csv", helpers + "\nreturn parseIndustries(csv);");
  const csv = 'Rank,Industry,Sector,Relative Strength,Percentile,1M_RS_Percentile,3M_RS_Percentile,6M_RS_Percentile,Tickers\n'
    + '1,"Semiconductors",Technology,116,97,88,99,95,"SMTC,NVDA,MPWR"\n'
    + '2,"Software—Infrastructure",Technology,89,76,62,50,32,"CRWD,PANW"\n'
    + '3,"Oil, Gas",Energy,84,70,68,62,55,"OXY,COP"';
  const result = parse(csv);
  eq(result.ratings.get("semiconductors").rs, 97);
  eq(result.ratings.get("software - infrastructure").rs, 76);
  eq(result.members.get("NVDA"), "Semiconductors");
  eq(result.ratings.get("oil, gas").name, "Oil, Gas");
} else if (mode === "groups") {
  const rs = { SMTC:98, MPWR:98, NVDA:91, CRWD:88, PANW:86, OXY:null };
  const inds = { SMTC:"Semiconductors", MPWR:"Semiconductors", NVDA:"Semiconductors",
    CRWD:"Software", PANW:"Software", OXY:"Unclassified" };
  const ranks = { Semiconductors:97, Software:76, Unclassified:null };
  const input = ["OXY","NVDA","PANW","CRWD","SMTC","MPWR"].map(code => ({code}));
  const window = { BFIndustryRS: {
    stockRS: code => rs[code], industryForCode: code => inds[code], industryRS: name => ranks[name]
  } };
  require("node:vm").runInNewContext(source, {window});
  const groups = window.BFReviewViews.groupRows(input);
  const result = {groups, all:groups.flatMap(group=>group.rows)};
  eq(result.groups.map(group => group.name), ["Semiconductors","Software","Unclassified"]);
  eq(result.groups[0].rows.map(row => row.code), ["MPWR","SMTC","NVDA"]);
  eq(result.all.map(row => row.code), ["MPWR","SMTC","NVDA","CRWD","PANW","OXY"]);
} else if (mode === "interaction") {
  const window = {}; require("node:vm").runInNewContext(source, {window});
  const views = window.BFReviewViews;
  const state = { expandedIndustries: new Set() };
  const preview = { hidden: false }, detail = { hidden: true };
  const card = { querySelector: selector => selector === ".industry-top3" ? preview : detail };
  const button = {
    dataset: { industry: "Semiconductors" }, expanded: "false",
    getAttribute() { return this.expanded; },
    setAttribute(_, v) { this.expanded = v; },
    closest: () => card
  };
  const click = (state,button) => views.toggleIndustryCard(button,state.expandedIndustries);
  click(state, button);
  eq([button.expanded, preview.hidden, detail.hidden, state.expandedIndustries.has("Semiconductors")],
     ["true", true, false, true]);
  click(state, button);
  eq([button.expanded, preview.hidden, detail.hidden, state.expandedIndustries.has("Semiconductors")],
     ["false", false, true, false]);
  // Both DOM subtrees keep object identity across expand / collapse.
  eq(card.querySelector(".industry-top3") === preview, true);
  eq(card.querySelector(".industry-group-body") === detail, true);

  const stock = {hidden:false, scrollTop:12};
  const industry = {hidden:true, scrollTop:0};
  const label = {textContent:"Stock"};
  const viewButton = {querySelector: () => label, setAttribute(){}, title:""};
  const selectedStrip = {replaceWith(x){this.replacement=x;}};
  const section = {
    dataset: {view:"STOCK"},
    querySelector(s) {
      return {".table-shell":stock,"[data-industry-list]":industry,
              '[data-action="toggle-view"]':viewButton,".selected-strip":selectedStrip}[s];
    }
  };
  const app = {innerHTML:"ORIGINAL",querySelector:()=>section};
  const s = views.createState("STOCK");
  s.viewScroll.INDUSTRY=35;
  views.toggleView(section,s);
  eq([stock.hidden,industry.hidden,industry.scrollTop,label.textContent,section.dataset.view],
     [true,false,35,"Industry","INDUSTRY"]);
  eq(app.innerHTML, "ORIGINAL");
  views.toggleView(section,s);
  eq([stock.hidden,industry.hidden,stock.scrollTop,label.textContent,section.dataset.view],
     [false,true,12,"Stock","STOCK"]);
}
"""


@pytest.mark.parametrize("filename,mode", [
    ("rs_runtime.js", "parse"),
    ("review_views.js", "groups"),
    ("review_views.js", "interaction"),
])
def test_executable_reference_fixtures(filename: str, mode: str) -> None:
    if not shutil.which("node"):
        pytest.skip("Node.js required for executable dashboard JavaScript tests")
    result = subprocess.run(
        ["node", "-e", NODE_TEST, str(DASH / filename), mode],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr

def test_desktop_toolbar_remains_single_row_and_mobile_min_width_override_works() -> None:
    assert ".results-toolbar { grid-template-columns: minmax(0,1fr) auto auto 34px 34px; gap: 6px; }" in CSS
    assert ".results-toolbar, .results-toolbar:not(.nothing)" not in CSS
    assert "grid-template-columns: minmax(0,1fr) 45px 80px 32px 32px;" in CSS
    assert ".results-section > .industry-list { order: 3; }" in CSS
    for action in ('toggle-view', 'copy-codes', 'toggle-filters'):
        assert f'data-action="{action}"' in APP + VIEWS


def test_failed_industry_refresh_clears_stale_industry_ranks() -> None:
    assert 'status: "error", ratings: new Map(),' in RS
    assert 'members: new Map(),' in RS
    assert "Do not mix new stock RS with an older industry's RS" in RS
    assert 'Industry RS unavailable' in VIEWS


def test_industry_keyboard_navigation() -> None:
    assert 'label="Industry review results"' in VIEWS
    assert 'industryShell.addEventListener("keydown", (event) => {' in VIEWS
    assert 'visibleRows.findIndex' in VIEWS
    assert "industryShell.scrollTop += rowRect.top-shellRect.top;" in VIEWS
    assert "scrollIntoView" not in APP



def test_view_switch_and_industry_accordion_do_not_rebuild_dashboard() -> None:
    switch = VIEWS.split("function applyView(", 1)[1].split("function createState(", 1)[0]
    toggle = VIEWS.split("function toggleIndustryCard(", 1)[1].split("function bindIndustryEvents(", 1)[0]
    assert "app.innerHTML" not in switch + toggle
    assert "render();" not in switch + toggle
    assert "window.scrollTo" not in switch + toggle
    assert "stock.hidden = state.view !== \"STOCK\"" in switch
    assert "industry.hidden = state.view !== \"INDUSTRY\"" in switch
    assert "preview.hidden = expanded;" in toggle
    assert "detail.hidden = !expanded;" in toggle
    assert "industry-group-metrics" in VIEWS
    assert 'Results</div>' in APP
    assert 'results · Sorted by' not in APP
    assert '.industry-group-body[hidden]' in CSS
    assert '.industry-top3[hidden]' in CSS


def test_rs_interaction_budget_and_vs_reference_centering() -> None:
    assert 'grid-template-columns: 16% 28% 10% 26% 20%;' in CSS
    assert 'width: 24px; flex: 0 0 24px;' in CSS
    assert 'th[data-field="current_vs_ibd_candidate_pct"] .table-sort-button' in CSS
    assert 'justify-content: center !important;' in CSS
    assert 'setTextIfChanged(summary, `${count} Results`)' in TABLE


def test_stock_only_reset_keeps_toolbar_controls_in_place() -> None:
    # Stock's sortable table retains its Reset state while Industry never offers
    # sorting; the summary grows into that grid slot so controls stay anchored.
    assert '.results-section[data-view="INDUSTRY"] .results-order-slot { display: none; }' in CSS
    assert '.results-section[data-view="INDUSTRY"] .results-summary { grid-column: 1 / span 2; }' in CSS
    for selector, col in (("view-switch", 3), ("copy-button", 4), ("mobile-filter-button", 5)):
        assert f'.results-section[data-view="INDUSTRY"] .{selector} {{ grid-column: {col}; }}' in CSS
    assert "state.view = state.view === \"STOCK\" ? \"INDUSTRY\" : \"STOCK\";" in VIEWS
    assert "switchReviewView(currentRows)" in APP
    assert "const sortStates = new Map();" in TABLE
    assert "syncDefaultSortButton(shell)" in TABLE


def test_industry_chevron_stays_on_title_row_and_count_is_grammatical() -> None:
    assert 'class="industry-chevron" viewBox="0 0 24 24" width="18" height="18"' in VIEWS
    assert 'stroke-linecap="round" stroke-linejoin="round"' in VIEWS
    assert "group.rows.length===1?\"stock\":\"stocks\"" in VIEWS
    assert ".industry-group-toggle {" in CSS
    assert 'class="industry-group-line"><span class="industry-title"><svg class="industry-chevron"' in VIEWS
    assert '${esc(group.name)}</span></span><span class="industry-group-metrics">' in VIEWS
    assert "display: block; width: 100%; min-width: 0;" in CSS
    assert ".industry-title { display: flex; align-items: center; gap: 12px; flex: 1; min-width: 0; }" in CSS
    assert ".industry-top3 { display: flex; gap: 6px; flex-wrap: wrap; padding-left: 30px; }" in CSS
    assert ".industry-title { gap: 9px; }" in CSS
    assert ".industry-top3 { padding-left: 27px; }" in CSS
    assert "flex: 0 0 18px; width: 18px; height: 18px;" in CSS
    assert "transform-origin: 50% 50%;" in CSS
    assert '.industry-group-toggle[aria-expanded="true"] .industry-chevron { transform: rotate(90deg); }' in CSS


def test_industry_rs_is_neutral_and_mobile_status_header_and_value_share_center() -> None:
    assert ".industry-group-rs strong { color: #B8D5E2;" in CSS
    assert 'grid-template-columns: 16% 28% 10% 26% 20%;' in CSS
    assert 'th[data-field="ibd_entry_status"] .table-header-control' in CSS
    assert 'th[data-field="ibd_entry_status"] .table-sort-button' in CSS
    assert 'td[data-field="ibd_entry_status"]' in CSS
    assert "justify-content: center !important;" in CSS
    assert "font-size: clamp(8px, 2.35vw, 10px);" in CSS
    assert "letter-spacing: -0.2px;" in CSS
