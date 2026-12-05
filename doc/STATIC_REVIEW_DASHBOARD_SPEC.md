# Static Breakout Pool Review Dashboard Spec

状态：当前唯一 Dashboard 心流 / 交互规范  
日期：2026-12-05

本文是静态 GitHub Pages Dashboard 的唯一交互规范。旧 Streamlit / AG Grid 时代的 Dashboard 设计文档已经删除；需要追溯设计演进时使用 Git 历史，不在当前文档目录保留重复规范。

## 1. 事实来源优先级

发生冲突时按以下顺序处理：

1. `quant_trade` 实际调用与 Yfinance_data 权威 Pool 发布契约；
2. `DESIGN_yfinance_data_midweek_review.md` 的数据 / 状态语义；
3. 本文的 Dashboard 心流、交互与公开展示契约。

不得为了视觉或前端实现修改权威 Pool 数据、Midweek projection、Entry Status、Breakout Price Quality 或跨仓库接口。

## 2. 产品目标与主心流

Dashboard 是高频 Review 工作台，不是分析报告。三个一级入口职责独立：

- **Pool**：当前候选池与周中/周末 Review，维持 Stock / Industry、Review Queue、筛选、排序、详情心流。
- **Exit Watch**：已离池或未观测 Cycle 的事件跟踪，重点查看 Pending Confirmed、Ceiling Reclaimed；继续保留 Complete / Midweek 及合法 fallback。
- **Structure**：当前不在 Pool 的最新结构观察（非历史 Cycle），保留结构状态筛选、最新日期和资格事实。

统一 `index.html` 容器与一套 Dock；`pool-exit-watch.html` 仅兼容旧链接，支持直达 `#exit` / `#structure`。Pool 为默认入口。Dock 只切换可见视图，不替代各视图的内部心流。首次请求、数据校验或首轮渲染失败时，重新进入对应视图允许重试；同一数据请求并发去重，校验与首轮渲染均成功后提交会话缓存，再释放 Pool 的 RS 和 Range 等依赖消费者。业务上合法的空/不可用快照不视为请求失败；RS 数据源错误沿用显式 Retry/Refresh。

Pool 用户应沿同一视图连续完成：

```text
数据状态
→ Period / Scope
→ Weekend Buy Point Changes / New Buy Points / Entry Status
→ 必要时 More Filters
→ Results / 排序 / Copy Codes
→ Selected Overview
→ 连续表格 Review
```

核心原则：

- **先知道当前数据语境，再筛选。**
- **快速条件优先，高级筛选按需展开。**
- **表格呈现当前机会，Selected Overview 紧贴结果并补充标的画像。**
- **默认排序提供起点，表头排序允许即时探索。**
- **RS 只是浏览器端外部 Reference context，不作为隐藏 Gate、Top3 或默认排序。**
- 不新增首页分析型图表，不让辅助信息打断 Review 流。

## 3. 当前技术边界

主体运行链路：

```text
Authoritative Pool CSV
→ Python projection / normalization
→ dashboard/build_static.py
→ public dashboard.json
→ HTML / CSS / vanilla JS
→ GitHub Pages
```

RS 独立链路：

```text
browser opens Pages
→ authoritative Dashboard already renders
→ rs_runtime.js fetches public Fred6725/rs-log
→ fills RS reference cells and Selected Overview
```

- Python 是 Pool 事实与投影权威层。
- BF `ceiling_reclaim` 作为独立候选规则展示为 `Ceiling Reclaim`，与 `ceiling` 共用 Ceiling 价格及形成日期的来源语义；仅在候选价与当前 Ceiling 匹配时附加其日期。周中 Carry 沿用既有候选归属与买点比较契约，不将收复日期冒充阻力形成日期，也不新增信号来源或修改交易规则。
- 浏览器负责展示、筛选、排序、选行、复制和响应式交互。
- `dashboard_data.js` 统一加载 Pool 与 Watch 两份独立权威 payload，合并同一资源的并发请求并复用成功结果；失败不污染其他资源。RS 继续用现有 provider 与同一 commit 的个股/行业快照，切换不重新请求，手动 Refresh 保持原语义；不新增 Watch RS 展示或交易口径。两份业务 payload 保持自己的权威日期与 fallback，不在浏览器跨快照拼接业务事实；整页刷新重新读取快照。
- `navigation_runtime.js` 单独管理导航、显隐及滚动位置；Pool 与 Watch 模块分别在首次进入时初始化；两种 Watch 视图共用一次启动和 payload，后续保留 DOM/业务状态。视图不共享筛选或选中状态。切换前关闭临时弹窗，隐藏视图的异步更新不得覆盖已保存的滚动位置。无需跨刷新或跨日期恢复。
- Watch 业务逻辑与样式分别位于 `watch_runtime.js` 和 `watch.css`，不复制旧页面实现。
- 不重新引入 Streamlit、AG Grid、服务端状态或第二套交易规则。
- `dashboard/services/` 属于跨仓库共享契约，不因前端重构随意移动或改名。
- RS 不进入 Python projection、`dashboard.json`、Pages build 或 Pages deploy 条件。
- RS 请求失败、数据落后或 ticker 缺失不能阻塞、替换或触发主体 Pages 发布。

## 4. 页面结构

固定从上到下：

```text
Header / Snapshot / Data State
Review Queue
  Period
  Scope
  What Changed / New Buy Points（仅合法 Midweek comparison）
  Entry Status cards
More Filters
Results summary + Copy Codes
Selected Overview
Decision Table
```

### 4.1 Period / Scope

- Midweek 有合法完整周 baseline：默认 `Midweek Review + Changes vs Weekend`。
- Midweek 无合法 baseline：允许查看当前周中 Pool，但关闭 Weekend Buy Point / New Buy Point 比较。
- Weekend：固定完整周语境，Scope 为 `All Signals`。
- 切换 Period 时清理不兼容的临时筛选；同一 Period 内的普通操作不应无故重置其它维度。

### 4.2 快速筛选

Midweek comparison 可用时显示两组 Buy Point 跟踪：

- `WHAT CHANGED`：锚定 Weekend 已建立的同一个 Buy Point，只展示 `Entered Buy Zone`、`Below Buy Point`、`Became Extended` 三种有 Review 价值的价格区域变化；
- `NEW BUY POINTS`：锚定本周相对 Weekend 新形成的结构 Buy Point，按当前价格位置显示 `In Buy Zone`、`Below Buy Point`、`Extended`。Buy Point 身份由 setup rule + 权威 anchor/resistance date 识别；box type 等属于结构元数据，trigger price 只是属性，均不能单独作为身份。

两组可以组合并按交集过滤；再次点击已选中的快捷项即可取消该项，因此不额外提供 `Clear filters`。Weekend baseline 日期沿用页面顶部 Snapshot/baseline 信息，不在快捷筛选面板重复占行。Carry / Reconfirmed / New 等 Signal Origin 只保留为内部 projection / audit 事实，不再作为用户 Quick Filter。

`Changes vs Weekend` 只包含上述 Weekend Buy Point 变化或 New Buy Point。Near Breakout 不属于变化队列，在该 Scope 下保留真实计数但灰显不可点击；切换到 `All Review` 后恢复原有行为。桌面与移动端使用同一套业务逻辑。

### 4.3 Entry Status

顺序固定：

```text
ACTIONABLE → UNCONFIRMED → BELOW_TRIGGER → EXTENDED
```

颜色只能强化语义，文字始终存在。

### 4.4 More Filters

默认收起，显示 `None` 或 `N active`。当前高级条件：

- Setup；
- Vs Buy Point Min / Max；
- Entry Volume Min；
- Weekly Volume Min。

Reset 仅在有高级筛选时出现，并只重置高级筛选。

#### Range 控件语义

Range 控件必须基于**当前 Review 语境中的实际数据范围**，不能使用固定兜底范围冒充数据边界。

当前语境包括：

```text
Period
+ Scope
+ Weekend Buy Point Change
+ New Buy Point
+ Entry Status
+ Setup
```

数值 Range 本身不参与自己的边界计算，避免拖动后把可调范围越缩越小。

具体规则：

- `Vs Buy Point · Min` 默认停在当前数据实际最小值；
- `Vs Buy Point · Max` 默认停在当前数据实际最大值；
- `Entry Volume Min`、`Weekly Volume Min` 默认停在当前数据实际最小值；
- 默认完整范围属于**未启用筛选**，因此 `More Filters · None` 必须保持正确；
- 未启用时标题显示 `Full range`，不使用 `Any` 表示滑块端点；
- Range 下方固定展示当前语境的左右数据边界；
- 用户把 Min 拖离左边界、或 Max 拖离右边界后，该条件才变为 active；
- 当前语境变化后，Range 边界同步更新；旧阈值若已落在新数据范围之外，必须归一化，不能出现 UI 数值与实际过滤状态不一致；
- 缺失值不用于计算数值边界；完整范围状态仍保持“未启用过滤”的原语义。

## 5. Results 与连续 Review

### 5.1 默认排序

- Midweek + Changes + 合法 baseline：`Review Priority`；
- 其它 Review：`Code`，保持中性、可预测；
- RS 不进入默认排序、Gate、Top3 或 Review Priority。

默认排序是进入队列的起点，不是强制锁定。

### 5.2 表头排序

Decision Table 的可见字段必须支持点击表头排序：

- 第一次点击：升序；
- 再次点击：降序；
- 当前列显示明确的 `↑ / ↓`；
- 数值列按数值排序；
- Entry Status 按业务状态顺序；
- Breakout Price Quality 按业务质量强度顺序；
- RS 可在加载成功后手工按 percentile 排序，`N/A` 无论升降序均保持最后；
- 自定义排序后的选中行、键盘 ↑↓ Review 和 Copy 顺序均跟随当前可见顺序；
- 用户手工排序后，筛选、Period 切换或其它全量重绘不得先闪回默认顺序再跳回手工顺序。

### 5.3 Breakout Price Quality 表头说明

该字段必须有独立说明入口，桌面 hover 与触屏点击均可访问；触屏命中区必须足够大，并且点击说明入口不得误触发该列排序。强度从强到弱：

```text
Powerful
Strong
Constructive
Marginal
Weak
```

说明使用倒三角 / 递减宽度与颜色深浅表达强度，并保留文字。语义固定为：

- Powerful：High close + full clearance
- Strong：One strong, one solid
- Constructive：Mixed but valid
- Marginal：Valid, little edge
- Weak：Low close

底部明确：`Price only: Close Position + Trigger Clearance. Volume is separate.`

不得在浏览器重新计算质量等级。

### 5.4 RS Reference

RS 是**附加参考信息**，不是策略评分，也不是官方 IBD RS。它与主体 Review 流保持弱关联：表格负责“一眼看强弱”，RS 表头负责“来源与数据状态”，Selected Overview 负责“当前 / 1M / 3M / 6M 百分位”。

数据源固定为 [`Fred6725 / rs-log`](https://github.com/Fred6725/rs-log) 的公开 `output/rs_stocks.csv`。RS 完全采用浏览器端 fail-soft 语义：

1. 主体 `dashboard.json` 先独立加载并完成页面渲染；
2. `rs_runtime.js` 再读取该 CSV 的最新公开 commit metadata，并用同一 commit SHA 读取 CSV；
3. 不把 RS 写入 Pool、Python projection、`dashboard.json` 或本仓库 PIT；
4. 首次加载尚未完成时，RS cell 显示 `—`，不使用 `N/A` 冒充“没有数据”；
5. 正常加载：主表只显示当前 percentile；Selected Overview 显示当前、1M、3M、6M ago percentile；
6. RS 更新时间等于当前 Pool snapshot：表头状态为 `Current`；
7. RS 更新时间早于当前 Pool snapshot：继续显示最近可用值，表头明确标记 `Older than Pool`；
8. RS 更新时间晚于当前 Pool snapshot：继续显示当前公开值，表头明确标记 `Newer than Pool`；
9. ticker 缺失：该 ticker 显示 `N/A`；GitHub / rs-log 不可用、CSV schema 异常或首次请求失败：整列显示 `N/A`；
10. RS 表头提供唯一的 Reference 信息入口，展示状态、RS update (ET)、Pool snapshot、来源链接与 `Refresh / Retry`；刷新失败但已有成功数据时，保留最后一次成功值并提示 refresh failed；
11. RS cell 本身不是独立按钮或 tooltip 入口；点击数字与点击该行其它普通区域一致，继续执行选行；
12. 不需要 exact-date gate，不因为 RS 状态重新发布 Pages，也不存在 RS schedule、RS-only Pages refresh 或 RS publish condition；
13. RS 获取只访问公开 GitHub API / raw 内容，不使用仓库 Token、API Key 或其它凭据；
14. RS 永远不进入 Gate、Top3、Review Priority 或默认排序；用户仍可主动点击 RS 表头做临时排序；
15. RS 说明在打开时必须有可感知的 modal/backdrop 状态与明确关闭入口；点击 backdrop 只关闭说明，不得穿透触发底层筛选或排序。

RS 数字保持中性色，不按高低染成绿 / 黄 / 红，避免视觉上把 Reference 误导成策略 Gate。

### 5.5 Selected Overview

Selected Overview 位于结果摘要和表格之间；选行后原地更新。桌面优先保持约 80–110px 高度，供连续 ↑↓ Review 使用。至少覆盖：

- Ticker / Industry、EPS YoY、Base Depth / Duration、距 52W High 百分比；Base 在数值下方显示 `Ceiling 价格 · YYYY-MM-DD → BO YYYY-MM-DD`，分别取权威 `ceiling`、`ceiling_date`、`breakout_date`，不得用 `buy_point_date` 代替突破日期；缺失的锚点单独省略；
- Pullback 保留固定槽位，避免 ↑↓ Review 时布局跳动；有证据时在主数值行显示 Depth / Duration / Dry；上游提供权威 `pullback_peak_date` / `pullback_peak_price` 时，在下方显示 `Start YYYY-MM-DD · Peak 00.00`。这里的 Start 使用本轮 Pullback profile 已采用的 peak bar 作为起点锚点；缺失时省略，不得由 Dashboard 根据 Duration、snapshot date 或行情反推；
- RS Reference 当前及 1M / 3M / 6M 百分位，缺失允许 `N/A`；
- 表格未显示的实际参考价：Signal 为 Buy Point，Watch 为 Watch Trigger；Signal 有 Entry Date 时显示，否则可显示 Buy Point Date；Watch 显示 Target Source。

结构日期统一显示完整 ISO 日期 `YYYY-MM-DD`，不按当前年份补全或缩写。表格继续呈现 Stage / Status、Setup、Vs Reference、Price Quality、Latest、Entry / Reason、Weekly Vol 和 RS。Selected Overview 不重复这些机会字段；没有二级 Detail 面板。Close Position、Range Ratio、Off Peak 等诊断字段保留在权威数据链路，不进入高频展示。选行时尽量保持当前 Review 行在视口中的位置。

## 6. 响应式与滚动

桌面优先保持 Review Queue、筛选入口、Results 与 Selected Overview 在表格前连续出现，减少视觉跳跃。

移动端：

- Header / Snapshot 保持现有展示，不引入自动折叠或持久化展开状态；
- Weekend 等无可切换 Scope 的语境中，`All Review · N` 仅作为 Review Queue 标题右侧的低强调状态文字；合法 Midweek comparison 的 `Changes vs Weekend / All Review` 仍保留真实 Scope 交互；
- More Filters 在未展开时不占独立一级行，入口与 Copy Codes 一起收敛到 Results 上方紧凑工具栏；展开后仍使用同一组权威筛选控件；
- Selected Overview 在窄屏将 EPS / To 52W High / RS Reference 收敛为身份区后的紧凑三列摘要；EPS 槽位固定，缺失显示 `N/A` / `—`；Base / Pullback 各占半宽并排结构块，各自允许 3–4 行上下文，在完整信息与垂直密度之间保持平衡；
- Selected Overview 在移动端位于 Results 工具栏之前，使选中标的画像紧贴 Status → Selected → Table 的连续 Review 心流；桌面布局顺序不变；
- RS 表头排序在移动端与桌面共享同一三态语义：首次点击降序、第二次升序、第三次恢复默认顺序；
- Period / Scope、Quick filters、Status cards 自动换行；
- 所有列表禁止横向滚动，保留既有宽度优先的列适配与详情补充；不得以裁切关键信息替代响应式布局。
- 移动端同一 Dock 紧凑常驻底部（52px 高，适配 safe area）；固定浮层不占据正常内容布局，不压缩列表高度；外层页面与必要的内层滚动末端留白，确保最后一行及展开详情能完整滚动到 Dock 上方。
- 桌面端复用同一 Dock 图标/文字/选中状态，左侧固定纵向浮层，隐藏时仅留窄触发条；鼠标进入展开、离开短延迟收起，支持键盘点击；仅宽屏且支持精确指针 Hover 的设备使用此模式，触屏横屏仍常驻底部。允许短暂覆盖，不改变现有 1500px 最大内容宽度或布局位置。
- 两端切换视图须保留独立筛选、排序、选中、展开及内外层滚动；断点切换不重建视图；返回或当前可见视图跨越内容断点时，同步桌面 Selected Overview 与移动行内详情的展示。Dock 三入口共用图标；Exit Watch 用虚线 Ceiling、跌破后等待确认的低位区间及收复路径，不用离开/下跌箭头。
- 表头排序、Quality 与 RS 说明必须支持触屏；
- RS cell 在移动端仍只负责选行，不弹出 cell tooltip；RS 表头信息入口在窄屏以紧凑 bottom-sheet 方式呈现；
- 不为移动端复制第二套业务逻辑。

## 7. 数据与公开安全契约

GitHub Pages 是公网资源。

- `dashboard.json` 行数据只能来自 `dashboard.build_static.PUBLIC_DASHBOARD_ROW_FIELDS`；
- Pool 新增字段默认 **不发布**；
- 新字段只有在 UI 明确使用且确认可公开后才加入白名单；
- `dashboard.json` 不发布 C Rank / Continuous C，也不发布 RS percentile；
- RS 由浏览器直接读取公开 GitHub API / raw 内容，不接收或转发仓库 Token、API Key 或其它凭据；
- 禁止账户、持仓、成本、订单、broker account hash、OAuth token、API key、密码或私有研究数据进入 payload；
- 浏览器未显示但收到的数据也视为已公开，因此不能依赖“前端不渲染”作为安全边界。

## 8. 验收

Dashboard 修改至少验证：

```bash
python dashboard/self_check.py \
  --csv us/breakout_follow_pool.csv \
  --midweek-csv us/breakout_follow_pool_midweek.csv
python -m pytest dashboard/tests -q
node --check dashboard/app.js
node --check dashboard/table_enhancements.js
node --check dashboard/rs_runtime.js
node --check dashboard/interaction_runtime.js
node --check dashboard/dashboard_data.js
node --check dashboard/navigation_runtime.js
node --check dashboard/watch_runtime.js
python dashboard/build_static.py --output /tmp/yfinance-dashboard-site
python security_scan.py --history
```

并检查：

- Midweek / Weekend 默认语境正确；
- Changes / All Signals 与 baseline 状态一致；
- Quick filters、Status、More Filters 不互相误重置；
- 默认 Range 显示当前语境真实边界，完整范围不显示 `Any`；
- Range 拖动后 active 状态与结果数量一致；
- Midweek Changes vs Weekend 默认 Review Priority，其余 Review 默认 Code；
- 主体页面在 RS 请求开始前即可正常使用；
- RS 首次加载时显示 `—`；Current / Older / Newer 状态可辨识；请求失败或 ticker 缺失时为 `N/A`；
- RS 表头 popover 可查看来源、RS update、Pool snapshot，并支持 Refresh / Retry；来源链接可跳转到 `Fred6725 / rs-log`；
- RS popover 打开时 modal 状态清晰，有明确关闭入口，backdrop 点击不穿透底层控件；
- 点击 RS 数字仍然选中该行，不打开独立 cell tooltip；Selected Overview 显示当前 / 1M / 3M / 6M；
- Base 展示权威 Ceiling 价格 / 日期与独立的 BO 日期，结构日期均为 `YYYY-MM-DD`；Pullback 不推算起始日期；
- RS 任一状态都不影响 Pool / Pages build 与 deploy；
- 表头排序、Quality tooltip、选行、键盘 ↑↓、Copy 顺序一致；Quality 说明触控不会误触排序；
- 选行只更新 Selected Overview，不滚动页面或表格；键盘 ↑↓ 仅在目标行超出表格可视区时调整表格内部纵向滚动，不调用页面级滚动；
- 筛选 / Period / Setup / Range 重绘后保留表格横向位置；
- 表格横向手势不逃逸，纵向到边界后能自然继续滚动外层页面；
- 生成的 `dashboard.json` 不含白名单之外的 Pool 列，不含 C Rank / Continuous C，也不含 RS percentile。

## 9. 文档维护规则

Dashboard 心流、交互或静态展示行为发生变化时只更新本文。

- 不新增第二份 Dashboard UX / flow / UI alignment 规范；
- 过时方案直接删除，Git 历史承担追溯职责；
- 数据 schema 与 Midweek 数据状态设计仍分别由其专门文档维护，不和本文重复。


### Structure Watch

The Dashboard offers a latest-only Structure Watch view independent of the Exit Watch period switch. It consumes `us/bf_structure_watch.csv` and one-row `us/bf_structure_watch_meta.csv`; these files are one deterministic observation snapshot, not a historical Cycle. Validate schema, CSV digest, actual latest Pool date/kind and Pool byte digest before displaying rows. Distinguish AVAILABLE, EMPTY, UNAVAILABLE, STALE, MISSING and INVALID. Do not fall back to an older complete observation. Project current events from authoritative dates by market week, mark provisional Midweek and limited history; use the published pre-breakout threshold including zero. Cross-link same-date/same-kind usable Exit Watch active/provisional rows only. No browser trading or admission rules, no download/SQLite side effects.
