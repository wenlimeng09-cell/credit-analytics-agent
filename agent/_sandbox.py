"""Maturity-gated, offline bad-debt scenarios at the parameter table's grain."""

from __future__ import annotations

import math
import re
from itertools import groupby
from pathlib import Path

from . import tools
from .charts import PRODUCT_LABELS

_SCENARIOS = {
    "conservative": ("保守版", 1.05, 1.02),
    "baseline": ("基准版", 1.00, 1.00),
    "optimistic": ("乐观版", 0.95, 0.96),
}

# The cost table has one row per day, channel and product. Allocate its spend to
# new orders at that grain before aggregating across dates, channels and tenors.
_SLICES_SQL = """
    SELECT o.product_line, o.loan_type, o.tenor_months, COUNT(*) AS orders,
           SUM(o.principal_amt::DECIMAL(18,2)) AS gmv_usd,
           SUM(o.interest_fee_amt::DECIMAL(18,2)) AS gross_income_usd,
           SUM(o.funding_cost_amt::DECIMAL(18,2)) AS funding_cost_usd,
           AVG(o.fpd7_flag) AS base_fpd7,
           SUM(o.principal_amt::DECIMAL(18,2) * o.fpd7_flag) AS base_overdue_principal_usd,
           p.growth_multiplier AS base_growth_multiplier,
           p.rollback_factor AS base_rollback_factor,
           SUM(CASE WHEN $3 AND o.loan_type = 'new'
                    THEN (c.ad_spend_usd / NULLIF(c.new_granted_cnt, 0))::DECIMAL(24,12)
                    ELSE 0 END) AS acq_cost_usd,
           COUNT(*) FILTER (WHERE o.fpd7_flag IS NULL OR o.principal_amt IS NULL
                              OR o.interest_fee_amt IS NULL OR o.funding_cost_amt IS NULL
                              OR ($3 AND o.loan_type = 'new'
                                  AND (c.ad_spend_usd IS NULL OR c.new_granted_cnt IS NULL
                                       OR c.new_granted_cnt <= 0))) AS missing_inputs
    FROM dwd_loan_orders o
    LEFT JOIN cfg_bad_debt_params p USING (product_line, loan_type, tenor_months)
    LEFT JOIN dim_channel_cost c
           ON $3 AND o.loan_type = 'new' AND o.grant_date = c.stat_date
          AND o.product_line = c.product_line AND o.channel = c.channel
    WHERE o.grant_month = $1 AND o.is_fpd7_mature
      AND ($2 IS NULL OR o.product_line = $2)
    GROUP BY ALL ORDER BY o.product_line, o.loan_type, o.tenor_months
"""


def _project_slice(row: dict, growth_scale: float, rollback_scale: float, shock: float) -> dict:
    # FPD7 is measured per order. Dollar losses are based on delinquent principal,
    # so orders with different ticket sizes keep their observed exposure.
    base_fpd7 = row["base_fpd7"]
    sim_fpd7 = min(1.0, base_fpd7 * (1.0 + shock))
    exposure_scale = sim_fpd7 / base_fpd7 if base_fpd7 else 0.0
    base_growth, base_rollback = row["base_growth_multiplier"], row["base_rollback_factor"]
    sim_growth, sim_rollback = base_growth * growth_scale, base_rollback * rollback_scale
    overdue = row["base_overdue_principal_usd"]
    base_loss = overdue * base_growth * base_rollback
    sim_loss = overdue * exposure_scale * sim_growth * sim_rollback
    margin = row["gross_income_usd"] - row["funding_cost_usd"] - row["acq_cost_usd"]
    gmv = row["gmv_usd"]
    return {
        **row,
        "product_label": PRODUCT_LABELS[row["product_line"]],
        "sim_fpd7": sim_fpd7,
        "sim_growth_multiplier": sim_growth,
        "sim_rollback_factor": sim_rollback,
        "base_loss_rate": base_loss / gmv,
        "sim_loss_rate": sim_loss / gmv,
        "base_bad_debt_usd": base_loss,
        "sim_bad_debt_usd": sim_loss,
        "base_net_profit_usd": margin - base_loss,
        "sim_net_profit_usd": margin - sim_loss,
        "base_ue_rate": (margin - base_loss) / gmv,
        "sim_ue_rate": (margin - sim_loss) / gmv,
    }


def _summary(slices: list[dict], prefix: str) -> dict:
    summary = {
        field: math.fsum(row[field] for row in slices)
        for field in ("gmv_usd", "gross_income_usd", "funding_cost_usd", "acq_cost_usd")
    }
    bad_debt = math.fsum(row[f"{prefix}_bad_debt_usd"] for row in slices)
    profit = math.fsum(row[f"{prefix}_net_profit_usd"] for row in slices)
    return {
        **summary,
        "orders": sum(row["orders"] for row in slices),
        "est_bad_debt_usd": bad_debt,
        "est_loss_rate": bad_debt / summary["gmv_usd"],
        "net_profit_usd": profit,
        "ue_rate": profit / summary["gmv_usd"],
    }


def run_bad_debt_sandbox(
    month: str = "2026-10",
    scenario: str = "conservative",
    fpd7_shock_pct: float = 0.0,
    include_acq_cost: bool = True,
    product_line: str | None = None,
    db_path: Path | None = None,
) -> dict:
    """Compare an unshocked baseline and a scenario. A shock of 0.10 means +10%."""
    if not isinstance(month, str) or not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", month):
        return tools._invalid("放款月应为 YYYY-MM。")
    if not isinstance(scenario, str) or scenario not in _SCENARIOS:
        return tools._invalid("请选择保守版、基准版或乐观版参数。")
    if product_line is not None and (
        not isinstance(product_line, str) or product_line not in PRODUCT_LABELS
    ):
        return tools._invalid("请选择有效的产品线。")
    if type(include_acq_cost) is not bool:
        return tools._invalid("计入获客成本应为布尔值。")
    if (
        type(fpd7_shock_pct) not in (float, int)
        or not math.isfinite(fpd7_shock_pct)
        or fpd7_shock_pct < -1.0
    ):
        return tools._invalid("FPD7 相对变动应为有限数值，最低为 -100%。")

    label, growth_scale, rollback_scale = _SCENARIOS[scenario]
    result = {
        "status": "OK",
        "month": month,
        "as_of_date": tools._AS_OF.isoformat(),
        "cutoff_date": tools._cutoff("fpd7_rate"),
        "product_line": product_line,
        "scenario": scenario,
        "scenario_label": label,
        "growth_scale": growth_scale,
        "rollback_scale": rollback_scale,
        "fpd7_shock_pct": fpd7_shock_pct,
        "include_acq_cost": include_acq_cost,
        "assumptions": [
            "仅纳入已满首期 7 天逾期观察期的放款订单，按产品线、贷款类型和期限匹配数仓参数。",
            "基准坏账额 = 成熟订单中首期逾期订单的本金合计 × 数仓成长倍数 × 数仓回退系数。",
            "情景 FPD7 = 基准订单 FPD7 ×（1 + 相对压力变动），逐切片最高 100%。",
            (
                "情景坏账额 = 基准逾期本金 × 情景与基准 FPD7 之比 × 情景成长倍数 × 情景回退系数。"
                "基准逾期订单数为零的切片，在相对压力下仍为零。"
            ),
            "获客投放按放款日、渠道、产品的首贷笔数均摊，续贷分摊额为零。",
            "净利润 = 息费收入 − 资金成本 − 预估坏账额 − 计入的获客成本。",
            "预估终损率和单位经济效益分别以坏账额、净利润除以成熟订单本金。",
        ],
    }
    with tools._connect(db_path) as db:
        total, mature = db.execute(
            """SELECT COUNT(*), COUNT(*) FILTER (WHERE is_fpd7_mature)
               FROM dwd_loan_orders WHERE grant_month = $month
                 AND ($product IS NULL OR product_line = $product)""",
            {"month": month, "product": product_line},
        ).fetchone()
        coverage = mature / total if total else None
        result["maturity_coverage"] = {"total": total, "mature": mature, "coverage": coverage}
        if not total:
            return {**result, "status": "NO_DENOMINATOR", "error": "所选放款月和产品没有订单。"}
        if coverage < tools._THRESHOLD:
            return {
                **result,
                "status": "INSUFFICIENT_MATURITY",
                "error": f"FPD7 成熟订单 {mature}/{total}，覆盖率 {coverage:.2%}，"
                f"低于 {tools._THRESHOLD:.0%} 门槛。",
            }
        rows = tools._query(db, _SLICES_SQL, [month, product_line, include_acq_cost])

    # Duplicate parameter or cost keys can multiply joined orders. Check the
    # independent maturity count before making any numerical forecast.
    if sum(row["orders"] for row in rows) != mature or any(
        row["missing_inputs"]
        or row["base_growth_multiplier"] is None
        or row["base_rollback_factor"] is None
        for row in rows
    ):
        return {
            **result,
            "status": "INCOMPLETE_DATA",
            "error": "请核查订单、坏账参数和获客成本的完整性。",
        }
    if any(row["gmv_usd"] <= 0 for row in rows):
        return {**result, "status": "NO_DENOMINATOR", "error": "存在无有效放款本金的测算切片。"}
    slices = []
    for row in rows:
        del row["missing_inputs"]
        slices.append(
            _project_slice(tools._json_value(row), growth_scale, rollback_scale, fpd7_shock_pct)
        )
    baseline, selected = _summary(slices, "base"), _summary(slices, "sim")
    comparisons = []
    for product, grouped in groupby(slices, key=lambda row: row["product_line"]):
        product_rows = list(grouped)
        base_product, sim_product = _summary(product_rows, "base"), _summary(product_rows, "sim")
        comparisons.append(
            {
                "product_line": product,
                "product_label": PRODUCT_LABELS[product],
                "base_bad_debt_usd": base_product["est_bad_debt_usd"],
                "sim_bad_debt_usd": sim_product["est_bad_debt_usd"],
                "base_ue_rate": base_product["ue_rate"],
                "sim_ue_rate": sim_product["ue_rate"],
            }
        )
    return {
        **result,
        "baseline_summary": baseline,
        "scenario_summary": selected,
        "deltas": {
            "loss_rate_delta_pp": (selected["est_loss_rate"] - baseline["est_loss_rate"]) * 100,
            "bad_debt_delta_usd": selected["est_bad_debt_usd"] - baseline["est_bad_debt_usd"],
            "net_profit_delta_usd": selected["net_profit_usd"] - baseline["net_profit_usd"],
            "ue_rate_delta_pp": (selected["ue_rate"] - baseline["ue_rate"]) * 100,
        },
        "product_comparison": comparisons,
        "slices": slices,
    }
