"""Deterministic reporting and monitoring on the local credit warehouse."""

from __future__ import annotations

import calendar
from datetime import date, timedelta
from pathlib import Path

from ._excel import export_bad_debt_excel, export_periodic_report_excel
from ._sandbox import run_bad_debt_sandbox
from .charts import CHANNEL_LABELS, PRODUCT_LABELS
from .tools import (
    _AS_OF,
    _THRESHOLD,
    _connect,
    _json_value,
    _query,
    analyze_bad_debt_and_profit_bridge,
    analyze_reloan_attribution,
    check_data_health,
)

__all__ = [
    "export_bad_debt_excel",
    "export_periodic_report_excel",
    "generate_periodic_report",
    "run_bad_debt_sandbox",
    "scan_anomaly_radar",
]


_REPORT_METRICS = (
    ("orders", "放款订单数", "integer"),
    ("elapsed_days", "已到数天数", "integer"),
    ("gmv_usd", "累计放款额（美元）", "money"),
    ("daily_avg_gmv_usd", "日均放款额（美元）", "money"),
    ("daily_avg_gmv_mom", "日均放款环比", "percent"),
    ("new_gmv_usd", "首贷放款额（美元）", "money"),
    ("repeat_gmv_usd", "续贷放款额（美元）", "money"),
    ("repeat_gmv_share", "续贷占比", "percent"),
    ("reloan_7d_rate", "7日复借率", "percent"),
    ("fpd7_rate", "成熟 FPD7", "percent"),
    ("est_loss_rate", "预估终损率", "percent"),
    ("ad_spend_usd", "获客投放花费（美元）", "money"),
    ("cpa_usd", "首贷 CPA（美元）", "money"),
)
_MATRIX_RATES = ("fpd7_rate", "est_loss_rate", "reloan_7d_rate")

_REPORT_ORDERS = """
    SELECT grant_month AS month, product_line, tenor_months, COUNT(*) AS orders,
           COUNT(DISTINCT grant_date) AS elapsed_days,
           ROUND(SUM(principal_amt), 2) AS gmv_usd,
           ROUND(SUM(CASE WHEN loan_type = 'new' THEN principal_amt ELSE 0 END), 2) AS new_gmv_usd,
           ROUND(SUM(CASE WHEN loan_type = 'repeat' THEN principal_amt ELSE 0 END), 2) AS repeat_gmv_usd,
           COUNT(*) FILTER (WHERE is_fpd7_mature) AS mature_orders,
           AVG(fpd7_flag) FILTER (WHERE is_fpd7_mature) AS fpd7_rate,
           CASE WHEN COUNT(*) FILTER (WHERE is_fpd7_mature
                                      AND (growth_multiplier IS NULL OR rollback_factor IS NULL)) = 0
                THEN SUM(principal_amt * fpd7_flag * growth_multiplier * rollback_factor)
                         FILTER (WHERE is_fpd7_mature)
                     / NULLIF(SUM(principal_amt) FILTER (WHERE is_fpd7_mature), 0)
           END AS est_loss_rate
    FROM dwd_loan_orders LEFT JOIN cfg_bad_debt_params USING (product_line, tenor_months, loan_type)
    WHERE grant_month IN (?, ?, ?)
    GROUP BY GROUPING SETS ((grant_month), (grant_month, product_line, tenor_months))
"""
_REPORT_RELOAN = """
    SELECT eligible_month AS month, product_line, tenor_months, SUM(eligible_user_cnt) AS eligible,
           SUM(CASE WHEN is_7d_mature THEN eligible_user_cnt ELSE 0 END) AS mature_eligible,
           SUM(granted_7d_cnt) FILTER (WHERE is_7d_mature)
             / NULLIF(SUM(eligible_user_cnt) FILTER (WHERE is_7d_mature), 0) AS reloan_7d_rate
    FROM dws_reloan_funnel WHERE eligible_month IN (?, ?)
    GROUP BY GROUPING SETS ((eligible_month), (eligible_month, product_line, tenor_months))
"""
_REPORT_COST = """
    SELECT stat_month AS month, ROUND(SUM(ad_spend_usd), 2) AS ad_spend_usd,
           SUM(ad_spend_usd) / NULLIF(SUM(new_granted_cnt), 0) AS cpa_usd
    FROM dim_channel_cost WHERE stat_month IN (?, ?) GROUP BY stat_month
"""
_REPORT_CHANNELS = """
    WITH loans AS (
        SELECT channel, COUNT(*) AS orders, COUNT(*) FILTER (WHERE loan_type = 'new') AS new_orders,
               ROUND(SUM(principal_amt), 2) AS gmv_usd, MAX(grant_date) AS latest_data_date
        FROM dwd_loan_orders WHERE grant_month = ? GROUP BY channel
    ), costs AS (
        SELECT channel, ROUND(SUM(ad_spend_usd), 2) AS ad_spend_usd,
               SUM(ad_spend_usd) / NULLIF(SUM(new_granted_cnt), 0) AS cpa_usd
        FROM dim_channel_cost WHERE stat_month = ? GROUP BY channel
    )
    SELECT p.channel, loans.orders, loans.new_orders, loans.gmv_usd, costs.ad_spend_usd,
           costs.cpa_usd, loans.latest_data_date,
           CASE WHEN p.status = 'DELAYED' AND p.latest_data_date < LEAST(p.as_of_date, ?)
                THEN '延迟待补' ELSE '正常' END AS pipeline_status
    FROM meta_pipeline_status p LEFT JOIN loans USING (channel) LEFT JOIN costs USING (channel)
    WHERE p.table_name = 'dwd_loan_orders' ORDER BY p.channel
"""


def _report_value(value, kind):
    if value is None:
        return "-"
    return format(value, {"integer": ",.0f", "money": ",.2f", "percent": ".2%"}[kind])


def _coverage(mature, total):
    return {
        "mature": mature,
        "total": total,
        "coverage": mature / total if total else None,
    }


def _covered(coverage):
    return coverage["coverage"] is not None and coverage["coverage"] >= _THRESHOLD


def _report_rates(orders, funnel, month_coverage=None):
    coverage = {
        "fpd7": _coverage(orders.get("mature_orders", 0), orders.get("orders", 0)),
        "reloan_7d": _coverage(
            funnel.get("mature_eligible", 0), funnel.get("eligible", 0)
        ),
    }
    # A published slice must clear both its own threshold and the full month's threshold.
    gates = month_coverage or coverage
    risk_ok = _covered(coverage["fpd7"]) and _covered(gates["fpd7"])
    reloan_ok = _covered(coverage["reloan_7d"]) and _covered(gates["reloan_7d"])
    rates = {
        "fpd7_rate": orders.get("fpd7_rate") if risk_ok else None,
        "est_loss_rate": orders.get("est_loss_rate") if risk_ok else None,
        "reloan_7d_rate": funnel.get("reloan_7d_rate")
        if reloan_ok and orders
        else None,
    }
    return rates, coverage


def _report_qa(coverage, elapsed, days, channels, matrix):
    restricted = any(not _covered(group) for group in coverage.values())
    maturity_detail = "，".join(
        f"{label}成熟覆盖 {_report_value(coverage[key]['coverage'], 'percent')}"
        f"（{coverage[key]['mature']:,}/{coverage[key]['total']:,}）"
        for key, label in (("fpd7", "FPD7"), ("reloan_7d", "7日复借"))
    )
    if restricted:
        maturity_detail += f'。低于 {_THRESHOLD:.0%} 的受限单元格已自动填 "-"。'
    else:
        maturity_detail += f"。两项均达到 {_THRESHOLD:.0%} 披露门槛。"
    partial = elapsed < days
    progress_detail = f"本月已到数 {elapsed}/{days} 天。"
    if partial:
        progress_detail += "月中累计额覆盖部分日期，按日均放款额环比。"
    else:
        progress_detail += "自然月日期已覆盖。"
    delayed = [row for row in channels if row["pipeline_status"] == "延迟待补"]
    delay_detail = "，".join(
        f"{row['channel_label']} 最新到数日为 {row['latest_data_date'] or '待补'}"
        for row in delayed
    )
    zero_rows = [row for row in matrix if row["orders"] == 0]
    fixed = all(
        row[key] is None and row[f"{key}_display"] == "-"
        for row in zero_rows
        for key in _MATRIX_RATES
    )
    zero_slices = "、".join(
        f"{r['product_line']} {r['tenor_months']} 期" for r in zero_rows
    )
    zero_detail = (
        f'{zero_slices}均无订单，订单数保留 0，比率与风险指标填 "-"。'
        if zero_rows
        else "所有切片均有订单。"
    )
    return [
        {
            "check_name": "观察期与成熟度拦截",
            "status": "WARN" if restricted else "PASS",
            "detail": maturity_detail,
        },
        {
            "check_name": "月中进度（MTD）折算校验",
            "status": "WARN" if partial else "PASS",
            "detail": progress_detail,
        },
        {
            "check_name": "渠道到数时效校验",
            "status": "WARN" if delayed else "PASS",
            "detail": f"{delay_detail}，缺失日期不计零。"
            if delayed
            else "各渠道已覆盖本期，管道状态正常。",
        },
        {
            "check_name": "零分母固定横线校验",
            "status": "PASS" if fixed else "BLOCK",
            "detail": zero_detail if fixed else "无订单切片出现数值比率，需核对。",
        },
    ]


def _report_markdown(period_month, month_end, summary, elapsed, days, checks):
    metrics = {row["key"]: row for row in summary}
    cells = {row["key"]: row["current_display"] for row in summary}
    daily_change = metrics["daily_avg_gmv_mom"]["current"]
    daily_comparison = "。上月缺少可比数据。"
    if daily_change is not None:
        daily_comparison = f"，较上月{'增长' if daily_change >= 0 else '下降'} {abs(daily_change):.2%}。"
    risk_notes = []
    for key in ("reloan_7d_rate", "fpd7_rate", "est_loss_rate"):
        row = metrics[key]
        if row["current"] is None:
            risk_notes.append(f"{row['metric']}暂缓披露。")
            continue
        line = f"{row['metric']}为 {row['current_display']}"
        if row["previous"] is not None:
            delta_pp = (row["current"] - row["previous"]) * 100
            if key == "fpd7_rate":
                # Reconcile FPD7 to the two disclosed rates, as on the radar.
                delta_pp = round(row["current"] * 100, 2) - round(
                    row["previous"] * 100, 2
                )
            line += f"，较上月的 {row['previous_display']}{'上升' if delta_pp >= 0 else '下降'} {abs(delta_pp):.2f} 个百分点"
        risk_notes.append(line + "。")
    mtd = elapsed < days
    lines = [
        f"# {period_month} 信贷经营{'周报（月中累计）' if mtd else '月报'}",
        "",
        (
            f"放款统计至 {min(month_end, _AS_OF).isoformat()}，已到数 {elapsed}/{days} 天。"
            f"风险观察截至 {_AS_OF.isoformat()}。金额单位为美元。"
        ),
        "",
        "## 放款与获客",
        "",
        f"本期放款 {cells['orders']} 笔，累计 {cells['gmv_usd']} 美元。日均放款 {cells['daily_avg_gmv_usd']} 美元"
        + daily_comparison,
        f"首贷放款 {cells['new_gmv_usd']} 美元，续贷放款 {cells['repeat_gmv_usd']} 美元，续贷占比 {cells['repeat_gmv_share']}。",
        f"获客投放花费 {cells['ad_spend_usd']} 美元，首贷 CPA 为 {cells['cpa_usd']} 美元。",
        "",
        "## 复借与风险",
        "",
        "".join(risk_notes),
        "",
        "## 交付口径",
        "",
        *[f"- {check['detail']}" for check in checks],
    ]
    return "\n".join(lines)


def generate_periodic_report(period_month: str, db_path: Path | None = None) -> dict:
    """Compare a grant month to its calendar predecessor using the registered credit metrics."""
    first = date.fromisoformat(f"{period_month}-01")
    previous_end = first - timedelta(days=1)
    previous = previous_end.strftime("%Y-%m")
    earlier = (previous_end.replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
    days = calendar.monthrange(first.year, first.month)[1]
    month_end = first.replace(day=days)
    with _connect(db_path) as db:
        orders = _query(db, _REPORT_ORDERS, [period_month, previous, earlier])
        reloan = _query(db, _REPORT_RELOAN, [period_month, previous])
        costs = {
            r["month"]: r for r in _query(db, _REPORT_COST, [period_month, previous])
        }
        channels = _query(db, _REPORT_CHANNELS, [period_month, period_month, month_end])

    order_groups = {
        (r["month"], r["product_line"], r["tenor_months"]): r for r in orders
    }
    funnel_groups = {
        (r["month"], r["product_line"], r["tenor_months"]): r for r in reloan
    }
    if (period_month, None, None) not in order_groups:
        raise ValueError(f"{period_month} 无放款记录。")

    values = {}
    monthly_coverage = {}
    for month, prior in ((period_month, previous), (previous, earlier)):
        key = (month, None, None)
        loan = order_groups.get(key)
        if not loan:
            values[month] = {}
            continue
        rates, monthly_coverage[month] = _report_rates(loan, funnel_groups.get(key, {}))
        daily = loan["gmv_usd"] / loan["elapsed_days"]
        prior_row = order_groups.get((prior, None, None))
        prior_daily = (
            prior_row["gmv_usd"] / prior_row["elapsed_days"] if prior_row else None
        )
        values[month] = {
            **loan,
            **rates,
            **costs.get(month, {}),
            "daily_avg_gmv_usd": daily,
            "daily_avg_gmv_mom": daily / prior_daily - 1 if prior_daily else None,
            "repeat_gmv_share": loan["repeat_gmv_usd"] / loan["gmv_usd"]
            if loan["gmv_usd"]
            else None,
        }
    summary = []
    for key, label, kind in _REPORT_METRICS:
        current, prev = (values[m].get(key) for m in (period_month, previous))
        summary.append(
            {
                "key": key,
                "metric": label,
                "format": kind,
                "current": current,
                "previous": prev,
                "current_display": _report_value(current, kind),
                "previous_display": _report_value(prev, kind),
            }
        )

    coverage = monthly_coverage[period_month]
    matrix = []
    for product, label in PRODUCT_LABELS.items():
        for tenor in (1, 3, 6):
            key = (period_month, product, tenor)
            loan = order_groups.get(key, {})
            rates, _ = _report_rates(loan, funnel_groups.get(key, {}), coverage)
            matrix.append(
                {
                    "product_line": product,
                    "product_label": label,
                    "tenor_months": tenor,
                    "orders": loan.get("orders", 0),
                    "gmv_usd": loan.get("gmv_usd", 0.0),
                    **rates,
                    **{
                        f"{k}_display": _report_value(v, "percent")
                        for k, v in rates.items()
                    },
                }
            )
    for row in channels:
        row["channel_label"] = CHANNEL_LABELS.get(row["channel"], row["channel"])
    elapsed = values[period_month]["elapsed_days"]
    checks = _report_qa(coverage, elapsed, days, channels, matrix)
    return _json_value(
        {
            "period_month": period_month,
            "previous_month": previous,
            "as_of_date": _AS_OF,
            "elapsed_days": elapsed,
            "calendar_days": days,
            "maturity_coverage": coverage,
            "executive_summary": summary,
            "product_kpi_matrix": matrix,
            "channel_acquisition": channels,
            "qa_checks": checks,
            "markdown_summary": _report_markdown(
                period_month, month_end, summary, elapsed, days, checks
            ),
        }
    )


def scan_anomaly_radar(db_path: Path | None = None) -> dict:
    """Evaluate the observation windows covered by the four offline Agent replays."""
    alerts = []

    def alert(identifier, severity, tag, title, highlight, detail, case=None, cta=None):
        alerts.append(
            {
                "id": identifier,
                "severity": severity,
                "tag": tag,
                "title": title,
                "metric_highlight": highlight,
                "detail": detail,
                "suggested_demo_case": case,
                "cta_label": cta,
            }
        )

    funnel = analyze_reloan_attribution("2026-10", "2026-11", db_path=db_path)
    if funnel["status"] == "OK":
        comparison = funnel["funnel_summary"]
        change = comparison["delta_pp"]["reloan_7d_rate"]
        if change is not None and change < -2.0:
            alert(
                "reloan",
                "high",
                "复借转化",
                "11 月 7 日复借率下跌",
                f"{change:+.2f} 个百分点",
                f"成熟客群的复借率由 10 月的 {comparison['base']['reloan_7d_rate']:.2%} "
                f"降至 {comparison['compare']['reloan_7d_rate']:.2%}，触及 -2.0 个百分点预警线。",
                "reloan_drop",
                "交给 Agent 深度归因",
            )

    # Check each cohort's own maturity before publishing a rate. The controls
    # overlap, so they are measured independently and never summed.
    with _connect(db_path) as db:
        raw_risk = _query(
            db,
            """
            SELECT grant_month, population, AVG(fpd7_flag) FILTER (WHERE is_fpd7_mature) AS fpd7
            FROM dwd_loan_orders
            CROSS JOIN (VALUES ('全部'), ('P1_Prime'), ('C1_Organic')) AS groups(population)
            WHERE grant_month IN ('2026-09', '2026-10')
              AND (population = '全部' OR product_line = population OR channel = population)
            GROUP BY grant_month, population
            HAVING COUNT(*) FILTER (WHERE is_fpd7_mature) >= ? * COUNT(*)
        """,
            [_THRESHOLD],
        )
        mtd = _query(
            db,
            """
            SELECT grant_month, elapsed_days, daily_avg_gmv_usd FROM vw_monthly_credit_summary
            WHERE grant_month IN ('2026-11', '2026-12') ORDER BY grant_month
        """,
            [],
        )
    risk = {(row["population"], row["grant_month"]): row["fpd7"] for row in raw_risk}
    sep, oct_ = (risk.get(("全部", month)) for month in ("2026-09", "2026-10"))
    if sep is not None and oct_ is not None and (oct_ - sep) * 100 > 2.0:
        bridge = analyze_bad_debt_and_profit_bridge(
            "2026-09", "2026-10", db_path=db_path
        )
        # This displayed difference reconciles exactly to the two published rates.
        displayed_change = round(oct_ * 100, 2) - round(sep * 100, 2)
        detail = (
            f"9 月 {sep:.2%}，10 月 {oct_:.2%}，触及 +2.0 个百分点预警线。"
            "展示差额按两个月已保留两位小数的比率相减。"
        )
        if bridge["status"] == "OK":
            profits = bridge["monthly_summary"]
            change = profits["compare"]["net_profit"] - profits["base"]["net_profit"]
            detail += f"含获客成本的预估净利润{'下降' if change < 0 else '增加'} {abs(change) / 10000:.2f} 万美元。"
        alert(
            "risk_profit",
            "high",
            "坏账与利润",
            "10 月成熟 FPD7 上升",
            f"{oct_:.2%}（{displayed_change:+.2f} 个百分点）",
            detail,
            "bad_debt_bridge",
            "交给 Agent 拆解利润桥",
        )

    health = check_data_health(db_path=db_path)
    partner = next(
        (r for r in health["delayed_channels"] if r["channel"] == "C5_PartnerAPI"), None
    )
    if partner and partner["lag_days"] > 0:
        tenors = [
            str(r["tenor_months"])
            for r in health["zero_denominator_combinations"]
            if r["product_line"] == "P4_Lite"
        ]
        detail = f"合作方导流 C5_PartnerAPI 最新到数日为 {partner['latest_data_date']}，缺失日期不计零。"
        if tenors:
            detail += (
                f"P4_Lite 的 {'、'.join(tenors)} 期切片无订单，风险比率显示为横线。"
            )
        alert(
            "partner_delay",
            "medium",
            "数据时效",
            "合作方导流渠道回传延迟",
            f"延迟 {partner['lag_days']} 天",
            detail,
            "delay_zero_denom",
            "交给 Agent 核验缺数",
        )

    november = next(
        (r for r in health["monthly_fpd7_coverage"] if r["grant_month"] == "2026-11"),
        None,
    )
    checks, details = [], []
    if november and november["fpd7_maturity_coverage"] < _THRESHOLD:
        checks.append(
            f"11 月成熟覆盖 {november['fpd7_maturity_coverage']:.1%} < {_THRESHOLD:.0%}"
        )
        details.append(
            f"11 月共有 {november['order_cnt']:,} 单，仅 {november['fpd7_mature_cnt']:,} 单成熟，整月 FPD7 暂缓披露。"
        )
    months = {r["grant_month"]: r for r in mtd}
    prev, current = months.get("2026-11"), months.get("2026-12")
    if current and current["elapsed_days"] < 31:
        checks.append(f"12 月 MTD {current['elapsed_days']}/31 天")
        if prev and prev["daily_avg_gmv_usd"]:
            daily_change = current["daily_avg_gmv_usd"] / prev["daily_avg_gmv_usd"] - 1
            details.append(f"按已到数日期计算，12 月日均放款环比 {daily_change:+.1%}。")
    if checks:
        alert(
            "maturity_mtd",
            "medium",
            "报告口径",
            "核对风险观察期与放款进度",
            " · ".join(checks),
            "".join(details),
            "maturity_mtd_trap",
            "交给 Agent 核对口径",
        )

    observed = []
    for cohort in ("P1_Prime", "C1_Organic"):
        before, after = (risk.get((cohort, m)) for m in ("2026-09", "2026-10"))
        if before is not None and after is not None:
            observed.append((cohort, after, (after - before) * 100))
    if len(observed) == 2:
        stable = all(abs(change) <= 2.0 for _, _, change in observed)
        evidence = "；".join(
            f"{code} 为 {value:.2%}（环比 {change:+.2f} 个百分点）"
            for code, value, change in observed
        )
        alert(
            "stable_cohorts",
            "ok" if stable else "medium",
            "成熟客群",
            "优质低风险包与自然流量的首逾表现" + ("稳定" if stable else "出现变动"),
            "波动均在 2.0 个百分点内" if stable else "波动超过 2.0 个百分点",
            f"10 月成熟 FPD7，{evidence}。",
        )
    return {"as_of_date": health["as_of_date"], "alerts": alerts}
