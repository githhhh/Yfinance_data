from __future__ import annotations

from collections import OrderedDict
from typing import Any


DISPLAY_VALUE_MAPS: dict[str, dict[str, str]] = {
    "signal": {"True": "Active Signal", "False": "Inactive"},
    "signal_source": {
        "10_wk_ema_touch_confirm": "10W EMA Touch",
        "ceiling_breakout": "Ceiling Breakout",
        "pivot": "Pivot",
        "three_weeks_tight_breakout": "Three Weeks Tight Breakout",
    },
    "ibd_candidate_signal_source": {
        "10_wk_ema_touch_confirm": "10W EMA Touch",
        "ceiling_breakout": "Ceiling Breakout",
        "pivot": "Pivot",
        "three_weeks_tight_breakout": "Three Weeks Tight Breakout",
    },
    "ibd_candidate_rule": {
        "ceiling": "Ceiling",
        "ceiling_pullback": "Ceiling Pullback",
        "ceiling_reclaim": "Ceiling Reclaim",
        "ma10_touch_confirm": "MA10 Touch",
        "pivot": "Pivot",
        "three_weeks_tight": "Three Weeks Tight",
    },
    "ibd_entry_rule": {
        "ceiling": "Ceiling",
        "ceiling_pullback": "Ceiling Pullback",
        "ceiling_reclaim": "Ceiling Reclaim",
        "ma10_touch_confirm": "MA10 Touch",
        "pivot": "Pivot",
        "three_weeks_tight": "Three Weeks Tight",
    },
    "ibd_entry_reject_reason": {
        "daily_volume_not_confirmed": "Volume Not Confirmed",
        "insufficient_volume_history": "Insufficient Volume History",
    },
    "ibd_entry_vol_or_reject": {
        "daily_volume_not_confirmed": "Volume Not Confirmed",
        "insufficient_volume_history": "Insufficient Volume History",
    },
}

DISPLAY_FORMAT_FIELDS = frozenset(DISPLAY_VALUE_MAPS)


def format_display_value(field: str, value: Any) -> str:
    """Return concise display copy without mutating raw dataframe values."""
    if value is None:
        return ""
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "<na>"}:
        return ""
    mapped = DISPLAY_VALUE_MAPS.get(field, {}).get(text)
    if mapped is not None:
        return mapped
    if "_" not in text:
        return text
    acronym_map = {"ema10": "EMA10", "ma10": "MA10", "wk": "W"}
    return " ".join(acronym_map.get(word.lower(), word.capitalize()) for word in text.split("_"))


def _tooltip_meta(
    tooltip_title: str,
    definition: str,
    count_basis: str,
    click_effect: str,
) -> dict[str, str]:
    return {
        "tooltip_title": tooltip_title,
        "definition": definition,
        "count_basis": count_basis,
        "click_effect": click_effect,
        "tooltip": "\n".join([definition, count_basis, click_effect]),
    }


STATUS_META = {
    "ACTIONABLE": {
        "label": "ACTIONABLE",
        "subtitle": "In 0%–5% Buy Zone",
        "tone": "green",
        "color": "#35df65",
        **_tooltip_meta(
            "ACTIONABLE",
            "含义：已完成入场确认，当前价位于买点上方 0%–5%。",
            "数量：当前范围内符合条件的标的数。",
            "点击：只看这类标的，并保留其他已选条件。",
        ),
    },
    "UNCONFIRMED": {
        "label": "UNCONFIRMED",
        "subtitle": "Waiting for Confirmation",
        "tone": "yellow",
        "color": "#ffd21f",
        **_tooltip_meta(
            "UNCONFIRMED",
            "含义：尚未满足日线入场确认条件。",
            "数量：当前范围内符合条件的标的数。",
            "点击：只看这类标的，并保留其他已选条件。",
        ),
    },
    "BELOW_TRIGGER": {
        "label": "BELOW TRIGGER",
        "subtitle": "Below Buy Point",
        "tone": "red",
        "color": "#f04444",
        **_tooltip_meta(
            "BELOW TRIGGER",
            "含义：当前价低于有效买点。",
            "数量：当前范围内符合条件的标的数。",
            "点击：只看这类标的，并保留其他已选条件。",
        ),
    },
    "EXTENDED": {
        "label": "EXTENDED",
        "subtitle": "Over 5% — Don't Chase",
        "tone": "blue",
        "color": "#2791ff",
        **_tooltip_meta(
            "EXTENDED",
            "含义：当前价已超过买点 5%，不宜追高。",
            "数量：当前范围内符合条件的标的数。",
            "点击：只看这类标的，并保留其他已选条件。",
        ),
    },
}


FLOW_CARD_META = {
    "BECAME_ACTIONABLE": {
        "label": "Entered Buy Zone",
        "symbol": "↘",
        "color": "#22c55e",
        **_tooltip_meta(
            "Entered Buy Zone",
            "含义：本次进入买点上方 0%–5% 区间。",
            "数量：当前范围内符合条件的标的数。",
            "点击：只看这类标的，并保留其他已选条件。",
        ),
    },
    "LEFT_ACTIONABLE": {
        "label": "Left Buy Zone",
        "symbol": "↗",
        "color": "#ff6f61",
        **_tooltip_meta(
            "Left Buy Zone",
            "含义：上次在买区，本次已离开买区。",
            "数量：当前范围内符合条件的标的数。",
            "点击：只看这类标的，并保留其他已选条件。",
        ),
    },
    "OTHER_CHANGES": {
        "label": "Other Changes",
        "symbol": "↔",
        "color": "#f59e0b",
        **_tooltip_meta(
            "Other Changes",
            "含义：状态发生变化，但不属于进入或离开买区。",
            "数量：当前范围内符合条件的标的数。",
            "点击：只看这类标的，并保留其他已选条件。",
        ),
    },
    "NEW": {
        "label": "New Signal",
        "symbol": "+",
        "color": "#22d3ee",
        **_tooltip_meta(
            "New Signal",
            "含义：本次首次出现。",
            "数量：当前范围内符合条件的标的数。",
            "点击：只看这类标的，并保留其他已选条件。",
        ),
    },
    "CARRY": {
        "label": "Carried Over",
        "symbol": "→",
        "color": "#94a3b8",
        **_tooltip_meta(
            "Carried Over",
            "含义：周末已有，本次继续保留。",
            "数量：当前范围内符合条件的标的数。",
            "点击：只看这类标的，并保留其他已选条件。",
        ),
    },
    "RECONFIRMED": {
        "label": "Reconfirmed",
        "symbol": "✓",
        "color": "#a78bfa",
        **_tooltip_meta(
            "Reconfirmed",
            "含义：原有信号本次再次确认。",
            "数量：当前范围内符合条件的标的数。",
            "点击：只看这类标的，并保留其他已选条件。",
        ),
    },
    "ENTERED_BUY_ZONE": {"label": "Entered Buy Zone", "symbol": "→", "color": "#22c55e", **_tooltip_meta("Entered Buy Zone", "含义：相对同一个 Weekend Buy Point，当前价格进入买点上方 0%–5% 区域。", "数量：当前范围内符合条件的标的数。", "点击：只看这类标的。")},
    "BELOW_BUY_POINT": {"label": "Below Buy Point", "symbol": "↓", "color": "#f04444", **_tooltip_meta("Below Buy Point", "含义：相对同一个 Weekend Buy Point，当前价格已位于买点下方。", "数量：当前范围内符合条件的标的数。", "点击：只看这类标的。")},
    "BECAME_EXTENDED": {"label": "Became Extended", "symbol": "↑", "color": "#2791ff", **_tooltip_meta("Became Extended", "含义：相对同一个 Weekend Buy Point，当前价格已超过买点 +5%。", "数量：当前范围内符合条件的标的数。", "点击：只看这类标的。")},
    "NEW_BP_BUY_ZONE": {"label": "In Buy Zone", "symbol": "•", "color": "#22c55e", **_tooltip_meta("In Buy Zone", "含义：本周形成了不同于 Weekend anchor 的新 Buy Point，当前价格位于其上方 0%–5%。", "数量：当前范围内符合条件的新 Buy Point 标的数。", "点击：切换到 Midweek Buy Point 上下文，不与 What Changed 交集；保留其他筛选。")},
    "NEW_BP_BELOW_BUY_POINT": {"label": "Below Buy Point", "symbol": "↓", "color": "#f04444", **_tooltip_meta("Below Buy Point", "含义：本周新增 Buy Point 已形成，但当前价格位于该买点下方。", "数量：当前范围内符合条件的新 Buy Point 标的数。", "点击：切换到 Midweek Buy Point 上下文，不与 What Changed 交集；保留其他筛选。")},
    "NEW_BP_EXTENDED": {"label": "Extended", "symbol": "↑", "color": "#2791ff", **_tooltip_meta("Extended", "含义：本周新增 Buy Point 已形成，当前价格已超过该买点 +5%。", "数量：当前范围内符合条件的新 Buy Point 标的数。", "点击：切换到 Midweek Buy Point 上下文，不与 What Changed 交集；保留其他筛选。")},
}


QUALITY_META = {
    "Powerful Breakout": {
        "label": "Powerful Breakout",
        "color": "#86efac",
        "borderColor": "#22c55e",
        "borderWidth": "5px",
        "backgroundImage": "linear-gradient(90deg, rgba(34, 197, 94, 0.26), rgba(34, 197, 94, 0.11))",
        "fontWeight": "700",
        "rule": "High close + full trigger clearance",
    },
    "Strong Breakout": {
        "label": "Strong Breakout",
        "color": "#4ade80",
        "borderColor": "rgba(34, 197, 94, 0.78)",
        "borderWidth": "4px",
        "backgroundImage": "linear-gradient(90deg, rgba(34, 197, 94, 0.18), rgba(34, 197, 94, 0.07))",
        "fontWeight": "700",
        "rule": "One dimension strongest, the other solid",
    },
    "Constructive Breakout": {
        "label": "Constructive Breakout",
        "color": "#4ade80",
        "borderColor": "rgba(34, 197, 94, 0.85)",
        "borderWidth": "3px",
        "backgroundImage": "linear-gradient(90deg, rgba(34, 197, 94, 0.10), rgba(34, 197, 94, 0.03))",
        "fontWeight": "600",
        "rule": "Mixed but valid price action",
    },
    "Marginal Breakout": {
        "label": "Marginal Breakout",
        "color": "#86c99d",
        "borderColor": "rgba(134, 239, 172, 0.42)",
        "borderWidth": "2px",
        "backgroundImage": "linear-gradient(90deg, rgba(34, 197, 94, 0.025), rgba(34, 197, 94, 0.005))",
        "fontWeight": "500",
        "rule": "Valid, but close and clearance are both thin",
    },
    "Weak Close": {
        "label": "Weak Close",
        "color": "#9eaaa2",
        "borderColor": "rgba(134, 239, 172, 0.20)",
        "borderWidth": "1px",
        "backgroundImage": "none",
        "fontWeight": "400",
        "rule": "Low close",
    },
}

QUALITY_BY_MATRIX_SCORE = {
    4: "Powerful Breakout",
    3: "Strong Breakout",
    2: "Constructive Breakout",
    1: "Marginal Breakout",
}
QUALITY_ORDER = {quality: rank for rank, quality in enumerate(QUALITY_META)}
QUALITY_ALIASES = {
    "Strong Close": "Strong Breakout",
    "Constructive Close (Tight)": "Constructive Breakout",
    "Constructive Close (High Close / Thin Thrust)": "Constructive Breakout",
    "High Close, Small Breakout": "Constructive Breakout",
    "Constructive Close": "Marginal Breakout",
}
QUALITY_ORDER.update({alias: QUALITY_ORDER[current] for alias, current in QUALITY_ALIASES.items()})


BOOLEAN_FIELDS = {
    "signal",
    "pullback_v_is_dry",
    "ibd_entry_valid",
    "is_bullish",
    "review_watch_active",
    "review_futu_actionable",
}

DATE_FIELDS = {
    "snapshot_date",
    "ibd_entry_date",
    "breakout_date",
    "ceiling_date",
    "pullback_peak_date",
}

NUMBER_FIELDS = {
    "pullback_dry_score",
    "ibd_candidate_price",
    "ibd_entry_price",
    "ibd_trigger_price",
    "ibd_entry_volume_ratio",
    "ibd_entry_close_vs_trigger_pct",
    "ibd_entry_close_position",
    "ibd_entry_breakout_range_ratio",
    "volume_ratio",
    "hold_return",
    "pct_above_ceiling",
    "touched_ema10_count",
    "mbox_count",
    "ceiling",
    "base_duration_weeks",
    "base_depth_pct",
    "base_mbox_count",
    "base_depth_abs",
    "pullback_count",
    "pullback_duration_weeks",
    "pullback_peak_price",
    "pullback_pct",
    "pullback_pct_off_peak",
    "eps_yoy_growth",
    "price_52_week_high",
    "dist_to_52w_high_pct",
    "latest_close",
    "current_vs_ibd_candidate_pct",
    "review_candidate_price",
    "review_current_vs_candidate_pct",
    "review_priority",
}

FILTER_FUNNEL_GROUPS = OrderedDict(
    [
        ("Route", ["ibd_candidate_rule"]),
        ("Entry Status", ["ibd_entry_status"]),
        (
            "Optional Quality Filters",
            ["current_vs_ibd_candidate_pct", "ibd_entry_volume_ratio", "volume_ratio"],
        ),
    ]
)

ALL_TABLE_COLUMNS = [
    "code",
    "snapshot_date",
    "sector",
    "industry",
    "eps_yoy_growth",
    "price_52_week_high",
    "dist_to_52w_high_pct",
    "signal",
    "signal_source",
    "ibd_candidate_rule",
    "ibd_candidate_signal_source",
    "breakout_date",
    "ibd_candidate_price",
    "ibd_trigger_price",
    "ibd_entry_valid",
    "ibd_entry_date",
    "ibd_entry_price",
    "ibd_entry_volume_ratio",
    "ibd_entry_vol_or_reject",
    "ibd_entry_close_vs_trigger_pct",
    "ibd_entry_close_position",
    "ibd_entry_breakout_range_ratio",
    "ibd_entry_rule",
    "ibd_entry_reject_reason",
    "ibd_candidate_extra",
    "ceiling",
    "ceiling_date",
    "base_duration_weeks",
    "pct_above_ceiling",
    "base_depth_abs",
    "base_depth_pct",
    "base_mbox_count",
    "mbox_count",
    "touched_ema10_count",
    "volume_ratio",
    "is_bullish",
    "pullback_count",
    "pullback_duration_weeks",
    "pullback_peak_date",
    "pullback_peak_price",
    "pullback_pct",
    "pullback_pct_off_peak",
    "pullback_dry_score",
    "ibd_entry_status",
    "latest_close",
    "current_vs_ibd_candidate_pct",
    "ibd_breakout_quality",
]

IBD_DECISION_COLUMNS = [
    "code",
    "ibd_entry_status",
    "ibd_candidate_rule",
    "current_vs_ibd_candidate_pct",
    "ibd_breakout_quality",
    "latest_close",
    "ibd_entry_vol_or_reject",
    "volume_ratio",
]
DEFAULT_TABLE_COLUMNS = IBD_DECISION_COLUMNS

SIGNAL_COLUMNS = [
    "code",
    "snapshot_date",
    "signal",
    "signal_source",
    "ibd_candidate_rule",
    "ibd_candidate_signal_source",
    "breakout_date",
]

IBD_COLUMNS = [
    "code",
    "ibd_candidate_price",
    "ibd_trigger_price",
    "ibd_candidate_extra",
    "ibd_entry_valid",
    "ibd_entry_date",
    "ibd_entry_price",
    "ibd_entry_volume_ratio",
    "ibd_entry_vol_or_reject",
    "ibd_entry_close_vs_trigger_pct",
    "ibd_entry_close_position",
    "ibd_entry_breakout_range_ratio",
    "ibd_entry_rule",
    "ibd_entry_reject_reason",
    "ibd_entry_status",
    "latest_close",
    "current_vs_ibd_candidate_pct",
]

VOLUME_PULLBACK_COLUMNS = [
    "code",
    "volume_ratio",
    "is_bullish",
    "pullback_count",
    "pullback_duration_weeks",
    "pullback_peak_date",
    "pullback_peak_price",
    "pullback_pct",
    "pullback_pct_off_peak",
    "pullback_dry_score",
    "hold_return",
]

LONG_FIELDS = {"ibd_entry_reject_reason", "ibd_candidate_extra"}


def _field(
    label: str,
    field_type: str,
    group: str,
    *,
    filterable: bool = True,
    sortable: bool = True,
    default_table: bool = False,
    custom_mode: bool = True,
    advanced_filter: bool = True,
    fmt: str | None = None,
    help_text: str = "",
) -> dict[str, object]:
    return {
        "label": label,
        "type": field_type,
        "group": group,
        "filterable": filterable,
        "sortable": sortable,
        "default_table": default_table,
        "custom_mode": custom_mode,
        "advanced_filter": advanced_filter,
        "format": fmt,
        "help": help_text,
    }


FIELD_CONFIG = OrderedDict(
    [
        (
            "code",
            _field(
                "Code",
                "text",
                "Identity",
                sortable=True,
                default_table=True,
                help_text="点击股票代码、Origin 标签或空白处选择该行；仅点击右侧复制按钮复制代码。",
            ),
        ),
        (
            "review_change_label",
            _field(
                "Change",
                "category",
                "Review",
                filterable=True,
                sortable=True,
                default_table=False,
                help_text="Signal origin and effective entry-status transition for this Midweek Review row.",
            ),
        ),
        ("review_signal_origin", _field("Origin", "category", "Review", default_table=False)),
        ("review_change_group", _field("Change Group", "category", "Review", default_table=False)),
        (
            "review_priority",
            _field(
                "Review Priority",
                "number",
                "Review",
                default_table=False,
                help_text="周中变化的默认复盘顺序；数值越小越应优先检查。",
            ),
        ),
        ("snapshot_date", _field("Snapshot Date", "date", "Identity")),
        ("signal", _field("Signal", "boolean", "Signal")),
        ("signal_source", _field("Signal Source", "category", "Signal", default_table=True)),
        (
            "ibd_candidate_rule",
            _field(
                "Setup",
                "category",
                "Buy Point",
                default_table=True,
                help_text="买点所依据的形态或触发结构。",
            ),
        ),
        (
            "ibd_candidate_price",
            _field(
                "Buy Point",
                "number",
                "Buy Point",
                default_table=True,
                fmt="0.00",
                help_text="当前复盘使用的有效买点价格。",
            ),
        ),
        ("ibd_candidate_signal_source", _field("IBD Candidate Signal Source", "category", "Candidate")),
        (
            "ibd_candidate_extra",
            _field(
                "IBD Candidate Extra",
                "text",
                "Candidate",
                filterable=False,
                sortable=False,
                default_table=False,
                advanced_filter=False,
            ),
        ),
        ("ibd_entry_valid", _field("IBD Entry Valid", "boolean", "IBD Entry", default_table=True)),
        ("ibd_entry_date", _field("IBD Entry Date", "date", "IBD Entry", default_table=True)),
        ("ibd_entry_price", _field("IBD Entry Price", "number", "IBD Entry", default_table=True, fmt="0.00")),
        ("ibd_trigger_price", _field("IBD Trigger Price", "number", "IBD Entry", fmt="0.00")),
        (
            "ibd_entry_volume_ratio",
            _field(
                "IBD Entry Volume Ratio",
                "number",
                "IBD Entry",
                default_table=True,
                fmt="0.00x",
                help_text="Breakout-day volume divided by recent average volume.",
            ),
        ),
        (
            "ibd_entry_close_vs_trigger_pct",
            _field(
                "Close vs Trigger",
                "number",
                "IBD Entry",
                default_table=True,
                fmt="0.00%",
                help_text="Close confirmation quality versus trigger price.",
            ),
        ),
        (
            "ibd_entry_close_position",
            _field(
                "Close Position",
                "number",
                "IBD Entry",
                default_table=True,
                fmt="0.00",
                help_text="Relative close position within daily high-low range (0 to 1).",
            ),
        ),
        (
            "ibd_entry_breakout_range_ratio",
            _field(
                "Breakout Range Ratio",
                "number",
                "IBD Entry",
                default_table=True,
                fmt="0.00x",
                help_text="Close-to-trigger distance as a proportion of the day's high-low range.",
            ),
        ),
        (
            "ibd_entry_vol_or_reject",
            _field(
                "Entry / Reason",
                "text",
                "IBD Entry",
                filterable=False,
                sortable=False,
                default_table=True,
                advanced_filter=False,
                help_text="日线突破确认：成功显示日线量比，未确认显示原因。",
            ),
        ),
        (
            "ibd_entry_status",
            _field(
                "Status",
                "category",
                "IBD Entry",
                filterable=True,
                default_table=True,
                advanced_filter=True,
                help_text="当前 IBD Review 状态。",
            ),
        ),
        (
            "ibd_breakout_quality",
            _field(
                "Breakout Price Quality",
                "category",
                "IBD Entry",
                filterable=True,
                default_table=True,
                advanced_filter=True,
                help_text=(
                    "Price-action quality based on Close Position and Trigger Clearance.\n"
                    "Volume confirmation is evaluated separately."
                ),
            ),
        ),
        (
            "latest_close",
            _field(
                "Latest",
                "number",
                "IBD Entry",
                filterable=False,
                default_table=True,
                advanced_filter=False,
                fmt="0.00",
                help_text="当前数据快照的最新收盘价，不是实时价格。",
            ),
        ),
        (
            "current_vs_ibd_candidate_pct",
            _field(
                "Vs Buy Point",
                "number",
                "IBD Entry",
                filterable=True,
                default_table=True,
                advanced_filter=True,
                fmt="0.00%",
                help_text="最新收盘价相对 Buy Point 的距离。",
            ),
        ),
        ("ibd_entry_rule", _field("IBD Entry Rule", "category", "IBD Entry")),
        (
            "ibd_entry_reject_reason",
            _field(
                "IBD Entry Reject Reason",
                "text",
                "IBD Entry",
                filterable=False,
                sortable=False,
                default_table=False,
                advanced_filter=False,
            ),
        ),
        (
            "volume_ratio",
            _field(
                "Weekly Vol",
                "number",
                "Volume/Pullback",
                filterable=True,
                default_table=True,
                advanced_filter=True,
                fmt="0.00x",
                help_text="当前周成交量相对 10 周均量的倍数。",
            ),
        ),
        ("hold_return", _field("Hold Return", "number", "Volume/Pullback", fmt="0.0%")),
        (
            "breakout_date",
            _field(
                "Breakout Date",
                "date",
                "Signal",
                filterable=True,
                default_table=True,
                advanced_filter=True,
            ),
        ),
        ("pct_above_ceiling", _field("Pct Above Ceiling", "number", "Risk / Structure", default_table=True, fmt="0.0%")),
        ("touched_ema10_count", _field("Touched EMA10 Count", "number", "Risk / Structure", default_table=True)),
        ("mbox_count", _field("M Box Count", "number", "Risk / Structure")),
        ("ceiling", _field("Ceiling", "number", "Risk / Structure", default_table=True, fmt="0.00")),
        ("ceiling_date", _field("Ceiling Date", "date", "Risk / Structure")),
        ("base_duration_weeks", _field("Base Duration Weeks", "number", "Risk / Structure")),
        ("base_depth_pct", _field("Base Depth Pct", "number", "Risk / Structure", fmt="0.0%")),
        ("base_mbox_count", _field("Base M Box Count", "number", "Risk / Structure")),
        ("base_depth_abs", _field("Base Depth Abs", "number", "Risk / Structure")),
        ("pullback_count", _field("Pullback Count", "number", "Risk / Structure", default_table=True)),
        (
            "pullback_duration_weeks",
            _field(
                "Pullback Duration Weeks",
                "number",
                "Risk / Structure",
                default_table=True,
                help_text="上游正式产出的回撤/巩固持续时间，用于 Continuation 信号的时长检查。",
            ),
        ),
        ("pullback_peak_date", _field("Pullback Peak Date", "date", "Risk / Structure")),
        ("pullback_peak_price", _field("Pullback Peak Price", "number", "Risk / Structure", fmt="0.00")),
        ("pullback_pct", _field("Pullback Pct", "number", "Risk / Structure", fmt="0.0%")),
        ("pullback_pct_off_peak", _field("Pullback Pct Off Peak", "number", "Risk / Structure", default_table=True, fmt="0.0%")),
        ("pullback_dry_score", _field(
            "Volume Contraction Score", "number", "Risk / Structure", default_table=True,
            help_text="0–3 points for volume trend, average and extreme low volume. Reference only.",
        )),
        ("pullback_v_is_dry", _field("Pullback V Is Dry", "boolean", "Risk / Structure")),
        ("is_bullish", _field("Is Bullish", "boolean", "Risk / Structure")),
        ("sector", _field("Sector", "category", "Grouping", default_table=True)),
        ("industry", _field("Industry", "category", "Grouping", default_table=True)),
        ("eps_yoy_growth", _field("EPS YoY Growth", "number", "Grouping", default_table=True, fmt="0.0%")),
        ("price_52_week_high", _field("Price 52 Week High", "number", "Grouping", default_table=True, fmt="0.00")),
        ("dist_to_52w_high_pct", _field("Distance To 52W High", "number", "Grouping", default_table=True, fmt="0.0%")),
    ]
)


def get_custom_mode_fields() -> list[str]:
    return [
        field
        for field in FIELD_CONFIG
        if FIELD_CONFIG[field].get("custom_mode") and field not in LONG_FIELDS
    ]


def get_filterable_fields() -> list[str]:
    fields: list[str] = []
    for group_fields in FILTER_FUNNEL_GROUPS.values():
        fields.extend(
            field
            for field in group_fields
            if field in FIELD_CONFIG
            and FIELD_CONFIG[field].get("filterable")
            and FIELD_CONFIG[field].get("advanced_filter")
        )
    return fields


def get_sortable_fields() -> list[str]:
    return [field for field in get_custom_mode_fields() if FIELD_CONFIG[field].get("sortable")]


def get_default_table_columns() -> list[str]:
    return [field for field in IBD_DECISION_COLUMNS if field in FIELD_CONFIG]


def get_midweek_table_columns() -> list[str]:
    columns = get_default_table_columns()
    return [columns[0], "review_change_label", *columns[1:]]


def get_column_view_fields(view_name: str) -> list[str]:
    if view_name == "IBD Decision":
        return [field for field in IBD_DECISION_COLUMNS if field in FIELD_CONFIG]
    if view_name == "All Fields":
        return get_all_table_columns()
    if view_name == "Signal":
        return [field for field in SIGNAL_COLUMNS if field in FIELD_CONFIG]
    if view_name == "IBD Entry":
        return [field for field in IBD_COLUMNS if field in FIELD_CONFIG]
    if view_name == "Volume/Pullback":
        return [field for field in VOLUME_PULLBACK_COLUMNS if field in FIELD_CONFIG]
    raise ValueError(f"Unknown column view: {view_name}")


def get_filter_funnel_groups() -> OrderedDict[str, list[str]]:
    return OrderedDict(
        (group, [field for field in fields if field in FIELD_CONFIG])
        for group, fields in FILTER_FUNNEL_GROUPS.items()
    )


def get_all_table_columns() -> list[str]:
    return [field for field in ALL_TABLE_COLUMNS if field in FIELD_CONFIG]


def get_field_label(field: str) -> str:
    return str(FIELD_CONFIG.get(field, {}).get("label", field))
