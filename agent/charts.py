"""Plotly figures for the offline credit tools. No Streamlit runtime required."""

from __future__ import annotations

import plotly.graph_objects as go

_BLUE = "#3056A0"
_TEAL = "#00877A"
_RED = "#C6464D"


def _figure(title: str, result: dict) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        template="plotly_white",
        title=title,
        colorway=[_BLUE, _TEAL],
        legend={"orientation": "h", "y": -0.17},
        margin={"l": 35, "r": 35, "t": 70, "b": 45},
    )
    if result.get("status") != "OK":
        fig.add_annotation(
            text=result.get("status", "Unavailable"),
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
    fig = _figure("7-day reloan funnel · share of eligible users", result)
    if result.get("status") != "OK":
        return fig
    for period in ("base", "compare"):
        metrics = result["funnel_summary"][period]
        counts = [metrics[k + "_cnt"] for k in ("eligible", "apply", "approved", "granted")]
        fig.add_funnel(
            name=result[period + "_month"],
            y=["Eligible", "Applied", "Approved", "Granted"],
            x=[n / counts[0] for n in counts],
            customdata=counts,
            texttemplate="%{x:.1%}",
            textposition="inside",
            hovertemplate="%{y} · %{customdata:,} users (%{x:.2%})<extra>%{fullData.name}</extra>",
        )
    fig.update_layout(funnelmode="group")
    return fig


def build_reloan_attribution_chart(attribution_result: dict, top_n: int = 8) -> go.Figure:
    result = attribution_result
    fig = _figure("7-day reloan change by segment", result)
    if result.get("status") != "OK":
        return fig
    rows = sorted(result["slices"], key=lambda r: -abs(r["total_effect_pp"]))[: max(0, top_n)]
    labels = [
        " · ".join(f"{r[k]}m" if k == "tenor_months" else str(r[k]) for k in result["dimensions"])
        for r in rows
    ]
    for effect in ("mix", "rate"):
        fig.add_bar(
            name=effect.title(),
            orientation="h",
            y=labels,
            x=[r[effect + "_effect_pp"] for r in rows],
            hovertemplate="%{y} · %{x:+.3f} pp<extra>%{fullData.name}</extra>",
        )
    fig.update_layout(barmode="relative", xaxis_title="Contribution (percentage points)")
    fig.update_yaxes(autorange="reversed", automargin=True)
    return fig


def build_profit_bridge_waterfall(bridge_result: dict) -> go.Figure:
    result = bridge_result
    fig = _figure("Estimated net profit bridge", result)
    if result.get("status") != "OK":
        return fig
    bridge = result["profit_bridge"]
    steps = {
        "Volume": "volume",
        "Yield & funding": "yield_and_funding",
        "Loss rate": "bad_debt_rate",
    }
    if result["include_acq_cost"]:
        steps["Acquisition"] = "acq_cost"
    amounts = [
        bridge["base_net_profit_usd"],
        *(bridge[k + "_effect_usd"] for k in steps.values()),
        bridge["compare_net_profit_usd"],
    ]
    fig.add_waterfall(
        x=[result["base_month"], *steps, result["compare_month"]],
        y=amounts,
        measure=["absolute", *(["relative"] * len(steps)), "total"],
        increasing_marker_color=_TEAL,
        decreasing_marker_color=_RED,
        totals_marker_color=_BLUE,
        text=[f"${v:,.0f}" for v in amounts],
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{x} · %{text}<extra></extra>",
    )
    fig.update_layout(yaxis_title="USD", showlegend=False)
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
    fig = _figure(title or sql_result.get("purpose") or y_col, sql_result)
    x = [row[x_col] for row in rows] if x_col else list(range(1, len(rows) + 1))
    fig.add_bar(x=x, y=[row[y_col] for row in rows], name=y_col)
    fig.update_layout(xaxis_title=x_col or "Row", yaxis_title=y_col, showlegend=False)
    return fig
