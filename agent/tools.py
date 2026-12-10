"""Offline, read-only credit analysis. Rates are ratios, contributions are pp or USD."""

from __future__ import annotations

import calendar
import json
import math
from datetime import date, time, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from . import semantic
from .guardrails import (
    inspect_result_guardrails,
    inspect_sql_semantic_warnings,
    validate_sql_safety,
)

Record = dict[str, Any]
_SCHEMA = semantic.load_schema_config()
_DB = semantic.ROOT_DIR / _SCHEMA["database"]
_AS_OF = date.fromisoformat(_SCHEMA["as_of_date"])
_REGISTRY = semantic.load_metrics_config()
_THRESHOLD = _REGISTRY["global_rules"]["maturity_coverage_threshold"]
_DIMS = ("product_line", "tenor_months", "channel")
_RISK_KEYS = ("product_line", "channel", "loan_type", "tenor_months")


def _cutoff(metric: str) -> str:
    days = _REGISTRY["metrics"][metric]["maturity_window_days"]
    return (_AS_OF - timedelta(days=days)).isoformat()


def _connect(path: str | Path | None) -> duckdb.DuckDBPyConnection:
    # Read-only alone would still allow arbitrary local file scans via table functions.
    return duckdb.connect(
        str(path or _DB), read_only=True, config={"enable_external_access": False}
    )


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if value is None or pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, Decimal):
        value = float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value if isinstance(value, (int, float, str)) else str(value)


def lookup_metric_spec(metric_query: str) -> Record:
    return semantic.lookup_metric_spec(metric_query)


def _invalid(message: str) -> Record:
    return {"status": "INVALID_ARGUMENT", "error": message, "warnings": []}


def run_safe_sql(
    sql: str, purpose: str = "", db_path: str | Path | None = None, max_rows: int = 100
) -> Record:
    safe, error = validate_sql_safety(sql)
    context = {"sql": sql, "purpose": purpose, "as_of_date": _AS_OF.isoformat()}
    if not safe:
        return {**context, "status": "BLOCKED_UNSAFE_SQL", "error": error, "warnings": []}
    if type(max_rows) is not int or max_rows < 0:
        return _invalid("max_rows must be a non-negative integer.")
    warnings = inspect_sql_semantic_warnings(sql)
    try:
        with _connect(db_path) as db:
            df = db.execute(sql).fetchdf(date_as_object=True)
    except duckdb.Error as exc:
        return {
            **context,
            "status": "SQL_ERROR",
            "error": str(exc),
            "warnings": warnings,
            "schema_hint": semantic.get_schema_summary_text(),
        }
    status, result_warnings = inspect_result_guardrails(df, sql)
    unique = {(w["code"], w["message"]): w for w in warnings + result_warnings}
    if status == "OK" and any(w["code"] == "INSUFFICIENT_MATURITY" for w in unique.values()):
        status = "INSUFFICIENT_MATURITY"
    return {
        **context,
        "status": status,
        "warnings": list(unique.values()),
        "columns": list(df.columns),
        "rows": _json_value(df.head(max_rows).to_dict("records")),
        "total_rows": len(df),
        "truncated": len(df) > max_rows,
    }


def _query(
    db: duckdb.DuckDBPyConnection, sql: str, params: list[Any], evidence: list[Record] | None = None
) -> list[Record]:
    if evidence is not None:
        evidence.append({"sql": sql.strip(), "parameters": params})
    result = db.execute(sql, params)
    names = [col[0] for col in result.description]
    return [dict(zip(names, row)) for row in result.fetchall()]


_RELOAN_COVERAGE = """
    SELECT eligible_month AS month, SUM(eligible_user_cnt) AS total,
           SUM(CASE WHEN is_7d_mature THEN eligible_user_cnt ELSE 0 END) AS mature
    FROM dws_reloan_funnel WHERE eligible_month IN (?, ?)
    GROUP BY eligible_month ORDER BY eligible_month
"""
_FPD_COVERAGE = """
    SELECT grant_month AS month, COUNT(*) AS total,
           COUNT(*) FILTER (WHERE is_fpd7_mature) AS mature
    FROM dwd_loan_orders WHERE {filters}
    GROUP BY grant_month ORDER BY grant_month
"""


def _check_coverage(
    db: duckdb.DuckDBPyConnection, result: Record, sql: str, params: list[Any], metric: str
) -> bool:
    rows = _query(db, sql, params, result["sql_evidence"])
    counts = {r["month"]: (r["total"], r["mature"]) for r in rows}
    coverage = {}
    for month in (result["base_month"], result["compare_month"]):
        total, mature = counts.get(month, (0, 0))
        coverage[month] = {
            "total": total,
            "mature": mature,
            "coverage": mature / total if total else None,
        }
    result["maturity_coverage"] = coverage
    missing = [m for m, c in coverage.items() if not c["total"]]
    low = [
        f"{m} ({c['coverage']:.2%})"
        for m, c in coverage.items()
        if c["total"] and c["coverage"] < _THRESHOLD
    ]
    if missing:
        status = "NO_DENOMINATOR"
        message = f"No {metric} denominator for {', '.join(missing)}."
    elif low:
        status = "INSUFFICIENT_MATURITY"
        message = f"{metric} coverage below {_THRESHOLD:.0%} for {', '.join(low)}."
    else:
        return True
    result["status"] = status
    result["warnings"].append({"code": status, "severity": "high", "message": message})
    return False


_COUNTS = ("eligible_cnt", "apply_cnt", "approved_cnt", "granted_cnt")
_RATES = ("apply_rate", "approval_rate", "grant_rate", "reloan_7d_rate")


def _funnel(counts: Record) -> Record:
    eligible, applied, approved, granted = (counts[k] for k in _COUNTS)
    return {
        **counts,
        "apply_rate": applied / eligible if eligible else None,
        "approval_rate": approved / applied if applied else None,
        "grant_rate": granted / approved if approved else None,
        "reloan_7d_rate": granted / eligible if eligible else None,
    }


def _decompose(rows: list[Record], result: Record) -> None:
    dims = result["dimensions"]
    months = (result["base_month"], result["compare_month"])
    groups = {m: {} for m in months}
    for row in rows:
        key = tuple(row[d] for d in dims)
        groups[row["eligible_month"]][key] = _funnel({k: row[k] for k in _COUNTS})

    base, compare = [
        _funnel({k: sum(r[k] for r in groups[m].values()) for k in _COUNTS}) for m in months
    ]
    delta = {
        k: (compare[k] - base[k]) * 100 if None not in (base[k], compare[k]) else None
        for k in _RATES
    }
    result["funnel_summary"] = {"base": base, "compare": compare, "delta_pp": delta}
    slices = []
    empty = _funnel(dict.fromkeys(_COUNTS, 0))
    left, right = (groups[m] for m in months)
    for key in sorted(left.keys() | right.keys()):
        a, b = left.get(key, empty), right.get(key, empty)
        s0 = a["eligible_cnt"] / base["eligible_cnt"]
        s1 = b["eligible_cnt"] / compare["eligible_cnt"]
        if not (s0 or s1):
            continue
        # Carry the observed rate only for attribution. Unobserved funnel metrics stay null.
        r0 = (a if s0 else b)["reloan_7d_rate"]
        r1 = (b if s1 else a)["reloan_7d_rate"]
        mix = (s1 - s0) * ((r0 + r1) / 2 - base["reloan_7d_rate"]) * 100
        rate = (r1 - r0) * (s0 + s1) / 2 * 100
        slices.append(
            {
                **dict(zip(dims, key)),
                "share_base": s0,
                "share_compare": s1,
                "rate_base": r0,
                "rate_compare": r1,
                **{f"{k}_base": v for k, v in a.items()},
                **{f"{k}_compare": v for k, v in b.items()},
                "mix_effect_pp": mix,
                "rate_effect_pp": rate,
                "total_effect_pp": mix + rate,
                "primary_driver": "mix" if abs(mix) > abs(rate) else "rate",
            }
        )
    slices.sort(key=lambda row: row["total_effect_pp"])
    mix = math.fsum(row["mix_effect_pp"] for row in slices)
    rate = math.fsum(row["rate_effect_pp"] for row in slices)
    total = delta["reloan_7d_rate"]
    result["decomposition_totals"] = {
        "total_delta_pp": total,
        "mix_effect_pp": mix,
        "rate_effect_pp": rate,
        "reconciliation_diff_pp": total - mix - rate,
    }
    result["slices"] = slices
    result["top_negative_drivers"] = [r for r in slices if r["total_effect_pp"] < 0][:5]
    result["top_positive_drivers"] = [r for r in reversed(slices) if r["total_effect_pp"] > 0][:5]


def analyze_reloan_attribution(
    base_month: str,
    compare_month: str,
    dimensions: list[str] | None = None,
    db_path: str | Path | None = None,
) -> Record:
    dims = list(_DIMS[:2]) if dimensions is None else dimensions
    if (
        not isinstance(dims, list)
        or not dims
        or any(d not in _DIMS for d in dims)
        or len(set(dims)) != len(dims)
    ):
        return _invalid(f"Choose one or more distinct dimensions from {_DIMS}.")
    result = {
        "status": "OK",
        "as_of_date": _AS_OF.isoformat(),
        "dimensions": dims,
        "base_month": base_month,
        "compare_month": compare_month,
        "cutoff_date": _cutoff("reloan_7d_rate"),
        "cutoff_note": f"Only mature cohorts eligible through {_cutoff('reloan_7d_rate')}.",
        "warnings": [],
        "sql_evidence": [],
    }
    params = [base_month, compare_month]
    with _connect(db_path) as db:
        if not _check_coverage(db, result, _RELOAN_COVERAGE, params, "7-day reloan"):
            return result
        sql = f"""
            SELECT eligible_month, {", ".join(dims)}, SUM(eligible_user_cnt) AS eligible_cnt,
                   SUM(apply_7d_cnt) AS apply_cnt, SUM(approved_7d_cnt) AS approved_cnt,
                   SUM(granted_7d_cnt) AS granted_cnt
            FROM dws_reloan_funnel
            WHERE eligible_month IN (?, ?) AND is_7d_mature
            GROUP BY ALL ORDER BY ALL
        """
        rows = _query(db, sql, params, result["sql_evidence"])
    _decompose(rows, result)
    return result


_RISK_SQL = """
    SELECT grant_month, product_line, channel, loan_type, tenor_months,
           COUNT(*) AS orders, SUM(principal_amt) AS gmv, SUM(interest_fee_amt) AS gross_income,
           SUM(funding_cost_amt) AS funding_cost, AVG(fpd7_flag) AS fpd7,
           growth_multiplier, rollback_factor
    FROM dwd_loan_orders JOIN cfg_bad_debt_params USING (product_line, loan_type, tenor_months)
    WHERE is_fpd7_mature AND {filters}
    GROUP BY ALL ORDER BY ALL
"""


def _profit_summary(slices: list[Record], acq: float) -> Record:
    totals = {
        k: math.fsum(s[k] for s in slices)
        for k in ("gmv", "gross_income", "funding_cost", "est_bad_debt")
    }
    gmv = totals["gmv"]
    profit = totals["gross_income"] - totals["funding_cost"] - totals["est_bad_debt"] - acq
    return {
        **totals,
        "acq_cost": acq,
        "gross_yield": totals["gross_income"] / gmv,
        "funding_rate": totals["funding_cost"] / gmv,
        "loss_rate": totals["est_bad_debt"] / gmv,
        "net_profit": profit,
        "ue_rate": profit / gmv,
    }


def _bridge(base: Record, compare: Record) -> Record:
    margin0 = base["gross_yield"] - base["funding_rate"]
    margin1 = compare["gross_yield"] - compare["funding_rate"]
    gmv = compare["gmv"]
    effects = {
        "volume_effect_usd": (gmv - base["gmv"]) * (margin0 - base["loss_rate"]),
        "yield_and_funding_effect_usd": gmv * (margin1 - margin0),
        "bad_debt_rate_effect_usd": -gmv * (compare["loss_rate"] - base["loss_rate"]),
        "acq_cost_effect_usd": base["acq_cost"] - compare["acq_cost"],
    }
    return {
        "base_net_profit_usd": base["net_profit"],
        **effects,
        "compare_net_profit_usd": compare["net_profit"],
        "reconciliation_diff_usd": compare["net_profit"]
        - base["net_profit"]
        - math.fsum(effects.values()),
    }


def _risk_changes(base: list[Record], compare: list[Record]) -> list[Record]:
    left, right = [
        {tuple(row[k] for k in _RISK_KEYS): row for row in period} for period in (base, compare)
    ]
    changes = []
    for key in sorted(left.keys() | right.keys()):
        a, b = left.get(key, {}), right.get(key, {})
        change = dict(zip(_RISK_KEYS, key))
        change.update(orders_base=a.get("orders", 0), orders_compare=b.get("orders", 0))
        for field in ("gmv", "fpd7", "effective_fpd7", "est_bad_debt"):
            default = None if "fpd7" in field else 0.0
            change[field + "_base"] = a.get(field, default)
            change[field + "_compare"] = b.get(field, default)
        change["est_bad_debt_delta_usd"] = (
            change["est_bad_debt_compare"] - change["est_bad_debt_base"]
        )
        changes.append(change)
    return sorted(changes, key=lambda r: r["est_bad_debt_delta_usd"], reverse=True)[:8]


def analyze_bad_debt_and_profit_bridge(
    base_month: str,
    compare_month: str,
    include_acq_cost: bool = True,
    fpd7_shock_pct: float = 0.0,
    target_product: str | None = None,
    db_path: str | Path | None = None,
) -> Record:
    """Forecast from slice-level order FPD7. A shock of 0.10 means a relative 10% increase."""
    if not math.isfinite(fpd7_shock_pct) or fpd7_shock_pct < -1:
        return _invalid("fpd7_shock_pct must be finite and at least -1.")
    evidence: list[Record] = []
    result = {
        "status": "OK",
        "as_of_date": _AS_OF.isoformat(),
        "base_month": base_month,
        "compare_month": compare_month,
        "include_acq_cost": include_acq_cost,
        "fpd7_shock_pct": fpd7_shock_pct,
        "target_product": target_product,
        "cutoff_date": _cutoff("fpd7_rate"),
        "cutoff_note": f"Only FPD7-mature grants through {_cutoff('fpd7_rate')}.",
        "warnings": [],
        "sql_evidence": evidence,
    }
    months = (base_month, compare_month)
    params = list(months)
    filters = "grant_month IN (?, ?)"
    if target_product is not None:
        filters += " AND product_line = ?"
        params.append(target_product)
    with _connect(db_path) as db:
        if not _check_coverage(db, result, _FPD_COVERAGE.format(filters=filters), params, "FPD7"):
            return result
        rows = _query(db, _RISK_SQL.format(filters=filters), params, evidence)
        costs = dict.fromkeys(months, 0.0)
        if include_acq_cost:
            sql = f"""
                SELECT stat_month, SUM(ad_spend_usd) AS spend FROM dim_channel_cost
                WHERE {filters.replace("grant_month", "stat_month")}
                GROUP BY stat_month ORDER BY stat_month
            """
            costs = {r["stat_month"]: r["spend"] for r in _query(db, sql, params, evidence)}

    periods = []
    for month, shock in ((base_month, 0.0), (compare_month, fpd7_shock_pct)):
        slices = [row.copy() for row in rows if row["grant_month"] == month]
        if (
            sum(r["orders"] for r in slices) != result["maturity_coverage"][month]["mature"]
            or costs.get(month) is None
        ):
            return {
                **result,
                "status": "INCOMPLETE_DATA",
                "error": f"Check parameter join and acquisition spend for {month}.",
            }
        if not sum(r["gmv"] for r in slices):
            return {**result, "status": "NO_DENOMINATOR", "error": f"Zero GMV for {month}."}
        for row in slices:
            effective = min(1.0, row["fpd7"] * (1 + shock))
            row["effective_fpd7"] = effective
            row["est_bad_debt"] = (
                row["gmv"] * effective * row["growth_multiplier"] * row["rollback_factor"]
            )
        periods.append(slices)
    base, compare = [_profit_summary(s, costs[m]) for s, m in zip(periods, months)]
    result["monthly_summary"] = {"base": base, "compare": compare}
    result["profit_bridge"] = _bridge(base, compare)
    result["top_worsening_risk_slices"] = _risk_changes(*periods)
    return result


def check_data_health(
    month: str | None = None,
    channel: str | None = None,
    db_path: str | Path | None = None,
) -> Record:
    filters, params = [], []
    for column, value in (("grant_month", month), ("channel", channel)):
        if value is not None:
            filters.append(f"{column} = ?")
            params.append(value)
    where = " AND ".join(filters) or "TRUE"
    evidence: list[Record] = []
    with _connect(db_path) as db:
        pipeline = _query(
            db,
            """
            SELECT * FROM meta_pipeline_status WHERE (? IS NULL OR channel = ?)
            ORDER BY table_name, channel
        """,
            [channel, channel],
            evidence,
        )
        coverage = _query(db, _FPD_COVERAGE.format(filters=where), params, evidence)
        missing = _query(
            db,
            f"""
            WITH products AS (SELECT DISTINCT product_line FROM dwd_loan_orders),
                 tenors AS (SELECT DISTINCT tenor_months FROM dwd_loan_orders),
                 observed AS (SELECT DISTINCT product_line, tenor_months
                              FROM dwd_loan_orders WHERE {where})
            SELECT product_line, tenor_months, 0 AS order_cnt FROM products CROSS JOIN tenors
            ANTI JOIN observed USING (product_line, tenor_months)
            ORDER BY product_line, tenor_months
        """,
            params,
            evidence,
        )
    return _json_value(
        {
            "status": "OK",
            "as_of_date": _AS_OF.isoformat(),
            "month": month,
            "channel": channel,
            "pipeline_status": pipeline,
            "sql_evidence": evidence,
            "delayed_channels": [r for r in pipeline if r["status"] == "DELAYED"],
            "maturity_cutoffs": {
                "fpd7_mature_grant_cutoff": _cutoff("fpd7_rate"),
                "reloan_7d_mature_cutoff": _cutoff("reloan_7d_rate"),
            },
            "mtd_info": {
                "month": _AS_OF.strftime("%Y-%m"),
                "elapsed_days": _AS_OF.day,
                "calendar_days": calendar.monthrange(_AS_OF.year, _AS_OF.month)[1],
            },
            "monthly_fpd7_coverage": [
                {
                    "grant_month": r["month"],
                    "order_cnt": r["total"],
                    "fpd7_mature_cnt": r["mature"],
                    "fpd7_maturity_coverage": r["mature"] / r["total"],
                }
                for r in coverage
            ],
            "zero_denominator_combinations": missing,
        }
    )


def _schema(name: str, description: str, properties: Record, *required: str) -> Record:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(required),
                "additionalProperties": False,
            },
        },
    }


_STRING = {"type": "string"}
_MONTH = {"type": "string", "description": "Calendar month YYYY-MM"}
_MONTHS = {"base_month": _MONTH, "compare_month": _MONTH}
OPENAI_TOOL_SCHEMAS = [
    _schema(
        "lookup_metric_spec",
        "Find credit metric definitions, rules and aliases.",
        {"metric_query": _STRING},
        "metric_query",
    ),
    _schema(
        "run_safe_sql",
        "Execute one read-only DuckDB SELECT or WITH query and inspect warnings.",
        {"sql": _STRING, "purpose": _STRING, "max_rows": {"type": "integer", "minimum": 0}},
        "sql",
    ),
    _schema(
        "analyze_reloan_attribution",
        "Decompose mature 7-day reloan changes into mix and rate effects.",
        {
            **_MONTHS,
            "dimensions": {
                "type": "array",
                "items": {"type": "string", "enum": list(_DIMS)},
                "minItems": 1,
                "uniqueItems": True,
            },
        },
        *_MONTHS,
    ),
    _schema(
        "analyze_bad_debt_and_profit_bridge",
        "Estimate bad debt and reconcile net profit in USD.",
        {
            **_MONTHS,
            "include_acq_cost": {"type": "boolean", "default": True},
            "fpd7_shock_pct": {
                "type": "number",
                "minimum": -1,
                "description": "Relative change, 0.10 = +10% in comparison month.",
            },
            "target_product": {
                "type": "string",
                "description": "Restrict both periods to this product.",
            },
        },
        *_MONTHS,
    ),
    _schema(
        "check_data_health",
        "Inspect ingestion delays, maturity, MTD and missing slices.",
        {"month": _MONTH, "channel": _STRING},
    ),
]
_TOOLS = {
    fn.__name__: fn
    for fn in (
        lookup_metric_spec,
        run_safe_sql,
        analyze_reloan_attribution,
        analyze_bad_debt_and_profit_bridge,
        check_data_health,
    )
}


_PARAMETERS = {
    schema["function"]["name"]: schema["function"]["parameters"] for schema in OPENAI_TOOL_SCHEMAS
}
_JSON_TYPES = {
    "string": (str,),
    "boolean": (bool,),
    "integer": (int,),
    "number": (float, int),
    "array": (list,),
}


def execute_tool(name: str, arguments: Record | str) -> Record:
    """Dispatch decoded arguments or a JSON tool call. Local database paths stay private."""
    if name not in _TOOLS:
        return _invalid(f"Unknown tool: {name}")
    try:
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        if not isinstance(arguments, dict):
            return _invalid("Expected a JSON object with public tool parameters.")
        params = _PARAMETERS[name]
        for key in params["required"]:
            if key not in arguments:
                return _invalid(f"Missing required parameter: {key}")
        kwargs = {}
        for key, value in arguments.items():
            spec = params["properties"].get(key)
            if spec is None:
                return _invalid(f"Invalid parameter: {key}")
            if value is None and key not in params["required"]:
                continue
            if type(value) not in _JSON_TYPES[spec["type"]]:
                return _invalid(f"Invalid parameter: {key}")
            kwargs[key] = value
        return _TOOLS[name](**kwargs)
    except (TypeError, ValueError, OverflowError) as exc:
        return _invalid(str(exc))
    except duckdb.Error as exc:
        return {"status": "SQL_ERROR", "error": str(exc), "warnings": []}
