"""Chinese presentation labels and Plotly figures for the credit workbench."""

from __future__ import annotations

import re

import plotly.graph_objects as go

_NAVY = "#1E3A8A"
_TEAL = "#0F766E"
_AMBER = "#D97706"
_ROSE = "#BE123C"
_FONT = '"PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif'

PRODUCT_LABELS = {
    "P1_Prime": "优质低风险包 P1_Prime",
    "P2_Core": "主力核心包 P2_Core",
    "P3_Growth": "高成长包 P3_Growth",
    "P4_Lite": "轻享小额包 P4_Lite",
}
CHANNEL_LABELS = {
    "C1_Organic": "自然流量 C1_Organic",
    "C2_SocialAds": "信息流广告 C2_SocialAds",
    "C3_Search": "搜索投放 C3_Search",
    "C4_Affiliate": "联盟创新渠道 C4_Affiliate",
    "C5_PartnerAPI": "合作方导流 C5_PartnerAPI",
}
STATUS_LABELS = {
    "OK": "成功",
    "HEALTHY": "正常",
    "DELAYED": "延迟待补",
    "INSUFFICIENT_MATURITY": "观察期不足",
    "NO_DENOMINATOR": "无有效分母",
    "SQL_ERROR": "SQL 报错",
    "BLOCKED_UNSAFE_SQL": "查询已拦截",
    "INVALID_ARGUMENT": "参数无效",
    "INCOMPLETE_DATA": "数据不完整",
    "ERROR": "执行失败",
    "MAX_STEPS": "已达步骤上限",
}
COLUMN_LABELS = {
    "grant_month": "放款月份",
    "grant_date": "放款日期",
    "daily_avg_gmv_usd": "日均放款额（美元）",
    "gmv_usd": "放款总额（美元）",
    "gmv": "放款总额（美元）",
    "new_gmv_usd": "首贷放款额（美元）",
    "repeat_gmv_usd": "复借放款额（美元）",
    "order_cnt": "放款订单数",
    "mature_order_cnt": "成熟订单数",
    "fpd7_rate": "首期7天逾期率",
    "fpd7": "首期7天逾期率",
    "cpa_usd": "首贷获客成本（美元）",
    "product_line": "产品线",
    "channel": "获客渠道",
    "tenor_months": "期数（月）",
    "loan_type": "贷款类型",
    "risk_tier": "风险等级",
    "eligible_date": "可复借日期",
    "eligible_month": "可复借月份",
    "eligible_user_cnt": "可复借人数",
    "apply_7d_cnt": "7日内申请人数",
    "approved_7d_cnt": "审批通过人数",
    "granted_7d_cnt": "实际放款人数",
    "granted_7d_gmv_usd": "7日复借放款额（美元）",
    "reloan_7d_rate": "7日复借率",
    "reloan_apply_rate": "7日复借申请率",
    "reloan_approval_rate": "复借审批通过率",
    "reloan_grant_rate": "复借审批后放款率",
    "mob1_d7_rate": "首月7天逾期率",
    "est_final_loss_rate": "预估终损率",
    "gross_yield_rate": "名义息费收益率",
    "est_ue_rate": "预估净收益率",
    "elapsed_days": "已过天数",
    "stat_month": "统计月份",
    "stat_date": "统计日期",
    "month": "月份",
    "date": "日期",
    "principal_amt": "放款本金（美元）",
    "ad_spend_usd": "投放金额（美元）",
    "new_granted_cnt": "首贷订单数",
    "table_name": "底表名称",
    "as_of_date": "统计截止日",
    "latest_data_date": "最新到数日",
    "lag_days": "滞后天数",
    "status": "管道状态",
    "note": "说明",
}
_CATEGORY_VALUES = {
    "product_line": PRODUCT_LABELS,
    "channel": CHANNEL_LABELS,
    "loan_type": {"new": "首贷", "repeat": "复借"},
    "status": STATUS_LABELS,
}


def executive_figure(title: str | None = None) -> go.Figure:
    """Keep titles, legends and plot areas on separate rows of the chart."""
    fig = go.Figure()
    fig.update_layout(
        template="plotly_white",
        title={
            "text": title,
            "x": 0.02,
            "xref": "container",
            "xanchor": "left",
            "y": 0.99,
            "yref": "container",
            "yanchor": "top",
            "font": {"size": 17, "color": "#0F172A"},
        },
        font={"family": _FONT, "size": 13, "color": "#475569"},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        colorway=[_NAVY, _TEAL, _AMBER, _ROSE],
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.04,
            "xanchor": "right",
            "x": 1,
            "font": {"size": 12},
            "bgcolor": "rgba(0,0,0,0)",
        },
        margin={"l": 36, "r": 28, "t": 76, "b": 42},
        hoverlabel={"bgcolor": "#FFFFFF", "bordercolor": "#E2E8F0", "font": {"color": "#0F172A"}},
        separators=".,",
    )
    for axis in (fig.update_xaxes, fig.update_yaxes):
        axis(automargin=True, griddash="dash", gridcolor="#E2E8F0", zerolinecolor="#CBD5E1")
    return fig


def _figure(title: str, result: dict) -> go.Figure:
    fig = executive_figure(title)
    if result.get("status") != "OK":
        fig.add_annotation(
            text=STATUS_LABELS.get(result.get("status"), "暂无可用数据"),
            showarrow=False,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
        )
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
    return fig


def build_reloan_funnel_chart(attribution_result: dict) -> go.Figure:
    """Normalize cohorts to their eligible populations and retain counts on hover."""
    result = attribution_result
    fig = _figure("7日复借转化漏斗（占可复借客群比例）", result)
    if result.get("status") != "OK":
        return fig
    for period in ("base", "compare"):
        metrics = result["funnel_summary"][period]
        counts = [metrics[k + "_cnt"] for k in ("eligible", "apply", "approved", "granted")]
        fig.add_funnel(
            name=result[period + "_month"],
            y=["可复借客群", "7日内申请", "审批通过", "实际放款"],
            x=[n / counts[0] for n in counts],
            customdata=counts,
            texttemplate="%{x:.1%}",
            textposition="inside",
            insidetextfont={"color": "#FFFFFF"},
            hovertemplate="%{y}：%{customdata:,} 人（转化占比 %{x:.2%}）<extra>%{fullData.name}</extra>",
        )
    fig.update_layout(funnelmode="group")
    fig.update_xaxes(visible=False)
    fig.update_yaxes(showgrid=False)
    return fig


def build_reloan_attribution_chart(attribution_result: dict, top_n: int = 8) -> go.Figure:
    result = attribution_result
    fig = _figure("各细分客群对复借率变化的贡献拆解", result)
    if result.get("status") != "OK":
        return fig
    rows = sorted(result["slices"], key=lambda r: -abs(r["total_effect_pp"]))[: max(0, top_n)]
    segments = [
        {
            key: f"{row[key]}期"
            if key == "tenor_months"
            else str(_CATEGORY_VALUES.get(key, {}).get(row[key], row[key]))
            for key in result["dimensions"]
        }
        for row in rows
    ]
    labels = [" · ".join(segment.values()) for segment in segments]
    for effect, label in (("mix", "客群结构效应"), ("rate", "组内转化变化")):
        fig.add_bar(
            name=label,
            orientation="h",
            y=labels,
            x=[r[effect + "_effect_pp"] for r in rows],
            hovertemplate="%{y}<br>贡献：%{x:+.3f} 个百分点<extra>%{fullData.name}</extra>",
        )
    # On narrow chat cards the legend wraps to two lines above the plot.
    fig.update_layout(barmode="relative", bargap=0.34, margin={"l": 12, "r": 16, "t": 100, "b": 35})
    fig.update_xaxes(title_text="对整体复借率的贡献（百分点）", title_font_size=12)
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont_size=12)
    if {"product_line", "channel"}.issubset(result["dimensions"]):
        ticktext = [
            " · ".join(v for k, v in segment.items() if k != "channel")
            + "<br>"
            + segment["channel"]
            for segment in segments
        ]
        fig.update_yaxes(tickmode="array", tickvals=labels, ticktext=ticktext, tickfont_size=11)
    return fig


def build_profit_bridge_waterfall(bridge_result: dict) -> go.Figure:
    result = bridge_result
    fig = _figure("预估净利润变动桥接分析（美元）", result)
    if result.get("status") != "OK":
        return fig
    bridge = result["profit_bridge"]
    steps = {
        "放款规模贡献": "volume",
        "息费与资金成本": "yield_and_funding",
        "预估终损率变动": "bad_debt_rate",
    }
    if result["include_acq_cost"]:
        steps["获客投放成本"] = "acq_cost"
    base = bridge["base_net_profit_usd"]
    effects = [bridge[key + "_effect_usd"] for key in steps.values()]
    compare = bridge["compare_net_profit_usd"]
    labels = [result["base_month"], *steps, result["compare_month"]]
    fig.add_waterfall(
        x=labels,
        y=[base, *effects, compare],
        measure=["absolute", *(["relative"] * len(steps)), "total"],
        increasing_marker_color=_TEAL,
        decreasing_marker_color=_ROSE,
        totals_marker_color=_NAVY,
        connector_line={"color": "#94A3B8", "width": 1, "dash": "dot"},
        text=[f"${base:,.0f}", *(f"${v:+,.0f}" for v in effects), f"${compare:,.0f}"],
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{x}<br>金额：%{text}<extra></extra>",
    )
    fig.update_layout(yaxis_title="金额（美元）", showlegend=False, waterfallgap=0.35)
    wrap = {
        "放款规模贡献": "放款<br>规模<br>贡献",
        "息费与资金成本": "息费与<br>资金<br>成本",
        "预估终损率变动": "预估<br>终损率<br>变动",
        "获客投放成本": "获客<br>投放<br>成本",
    }
    fig.update_xaxes(
        type="category",
        showgrid=False,
        tickmode="array",
        tickvals=labels,
        tickangle=0,
        ticktext=[wrap.get(label, label.replace("-", "<br>") + "月") for label in labels],
        tickfont_size=11,
    )
    fig.update_yaxes(tickformat=",.0f")
    return fig


def build_bad_debt_sandbox_chart(sandbox_data: dict) -> go.Figure:
    """Compare simulated and baseline losses for the same mature orders."""
    fig = _figure("分产品预估坏账额对比", sandbox_data)
    if sandbox_data.get("status") != "OK":
        return fig
    rows = sandbox_data["product_comparison"]
    products = [row["product_label"] for row in rows]
    for key, label in (
        ("base_bad_debt_usd", "基准预估坏账额"),
        ("sim_bad_debt_usd", "当前情景预估坏账额"),
    ):
        fig.add_bar(
            name=label,
            orientation="h",
            y=products,
            x=[row[key] for row in rows],
            hovertemplate="%{y}<br>%{fullData.name}　%{x:,.2f} 美元<extra></extra>",
        )
    fig.update_layout(
        height=240 + 48 * len(products),
        barmode="group",
        bargap=0.32,
        legend={"x": 0.5, "xanchor": "center"},
        margin={"l": 12, "r": 20, "t": 100, "b": 42},
    )
    fig.update_xaxes(title_text="预估坏账额（美元）", tickformat=",.0f", nticks=4, rangemode="tozero")
    fig.update_yaxes(
        autorange="reversed",
        showgrid=False,
        tickmode="array",
        tickvals=products,
        ticktext=[product.split(" ", 1)[0] for product in products],
    )
    return fig


def build_generic_sql_chart(
    sql_result: dict,
    x_col: str | None = None,
    y_col: str | None = None,
    title: str | None = None,
) -> go.Figure | None:
    """Infer a category and numeric measure. Preserve gaps and avoid plotting blocked metrics."""
    rows = sql_result.get("rows")
    if sql_result.get("status") != "OK" or not rows:
        return None
    columns = sql_result["columns"]
    numeric = []
    for col in columns:
        values = [row[col] for row in rows if row[col] is not None]
        if values and all(type(value) in (int, float) for value in values):
            numeric.append(col)
    if x_col is None:
        x_col = next((col for col in columns if col not in numeric and col != y_col), None)
        if x_col is None and len(columns) > 1:
            x_col = next(col for col in columns if col != y_col)
    if y_col is None:
        y_col = next((col for col in numeric if col != x_col), None)
    if y_col not in numeric or (x_col is not None and x_col not in columns) or x_col == y_col:
        return None

    x_label = COLUMN_LABELS.get(x_col, x_col) if x_col else "行号"
    y_label = COLUMN_LABELS.get(y_col, y_col)
    purpose = sql_result.get("purpose") or ""
    if re.search(r"[\u3400-\u9fff]", purpose):
        purpose = purpose.replace(" · USD", "（美元）").replace("USD", "美元")
    else:
        purpose = f"按{x_label}查看{y_label}" if x_col else f"查询结果 · {y_label}"
    fig = executive_figure(title or purpose)
    x = [row[x_col] for row in rows] if x_col else list(range(1, len(rows) + 1))
    if categories := _CATEGORY_VALUES.get(x_col):
        x = [categories.get(value, value) if isinstance(value, str) else value for value in x]
    tickformat = None
    hover_value = "%{y:,}"
    if y_col.endswith("_rate") or y_col == "fpd7":
        tickformat, hover_value = ".1%", "%{y:.2%}"
    elif "美元" in y_label:
        tickformat, hover_value = ",.0f", "%{y:,.2f}"
    fig.add_bar(
        x=x,
        y=[row[y_col] for row in rows],
        name=y_label,
        marker_color=_NAVY,
        hovertemplate=f"{x_label}：%{{x}}<br>{y_label}：{hover_value}<extra></extra>",
    )
    fig.update_layout(xaxis_title=x_label, yaxis_title=y_label, showlegend=False, bargap=0.35)
    fig.update_xaxes(showgrid=False)
    if (
        x_col
        and x_col.endswith(("month", "date"))
        and all(
            isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}(?:-\d{2})?", value)
            for value in x
            if value is not None
        )
    ):
        # Keep actual dates on a continuous timeline. Sub-day/month auto ticks otherwise
        # repeat identical labels and may invent the appearance of extra observations.
        dates = sorted({value for value in x if isinstance(value, str)})
        monthly = x_col.endswith("month")
        max_ticks = 4 if monthly else 5
        if len(dates) > max_ticks:
            dates = [dates[round(i * (len(dates) - 1) / (max_ticks - 1))] for i in range(max_ticks)]
        same_year = len({value[:4] for value in dates}) == 1
        date_format = "%Y-%m" if monthly else "%Y-%m-%d"
        fig.update_xaxes(
            type="date",
            tickmode="array",
            tickvals=dates,
            tickformat="%m-%d" if same_year and not monthly else date_format,
            hoverformat=date_format,
            tickfont_size=12,
            tickangle=0,
        )
    fig.update_yaxes(tickformat=tickformat)
    return fig
